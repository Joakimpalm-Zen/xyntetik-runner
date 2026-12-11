#include "envelope.h"
#include "json.h"
#include "compat.h"
#include "ed25519.h"
#include "mldsa.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#ifndef O_BINARY
#define O_BINARY 0
#endif

static void bytes_to_hex(const uint8_t *b, size_t n, char *out);

// ---- SHA-256 (FIPS 180-4) --------------------------------------------------
// First written to verify a sidecar's artifact.sha256 against the file that
// was actually loaded (Unit 7); now every artifact hash goes through it (the
// training, quantize and merge records, downloads, bundles, lineage, the
// transcript chain). Kept local so this stays a leaf translation unit: the C
// test links envelope.c + json.c and nothing else. It streams a file in a
// fixed buffer, so a large GGUF costs one sequential pass and no extra
// memory.
typedef struct {
    uint32_t h[8];
    uint64_t len;        // total bytes fed
    uint8_t  buf[64];
    size_t   n;          // bytes buffered in `buf`
} sha256_ctx;

static uint32_t sha_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_init(sha256_ctx *c) {
    static const uint32_t iv[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c->h, iv, sizeof iv);
    c->len = 0;
    c->n = 0;
}

static const uint32_t sha_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

// The portable compression function: FIPS 180-4 as written.
static void sha256_block(sha256_ctx *c, const uint8_t *p) {
    const uint32_t *k = sha_k;
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)p[i * 4] << 24 | (uint32_t)p[i * 4 + 1] << 16 |
               (uint32_t)p[i * 4 + 2] << 8 | (uint32_t)p[i * 4 + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3];
    uint32_t e = c->h[4], f = c->h[5], g = c->h[6], hh = c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + k[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += hh;
}

static void sha256_blocks_portable(sha256_ctx *c, const uint8_t *p, size_t nb) {
    for (; nb; nb--, p += 64) sha256_block(c, p);
}

// The CPUs' SHA-256 instructions compute the same function about ten times
// faster (2.1 GB/s against 0.21 on an Apple M1, 2.5 against 0.47 on an AMD
// Threadripper core): a model file's hash in the training, quantize and merge
// records, the download check and the bundle checks went from 23 s (x86)
// or about a minute (M1) per 12 GB to 5 or 6 s. A digest is defined by FIPS 180-4, so
// the backends must agree on every input (tests/test_sha256.c checks each
// one the host has against reference digests and against the portable
// code). The instructions are used where the running CPU has them; the
// build's -march does not have to (Apple clang's -march=native leaves them
// out, and a release builds for x86-64-v3).
#if defined(__aarch64__) && (defined(__clang__) || defined(__ARM_FEATURE_SHA2))
#include <arm_neon.h>
#if defined(__linux__) && !defined(__ARM_FEATURE_SHA2)
#include <sys/auxv.h>
#endif
#define SHA_HW 1
#if defined(__clang__)
__attribute__((target("sha2")))
#endif
static void sha256_blocks_hw(sha256_ctx *c, const uint8_t *p, size_t nb) {
    uint32x4_t s0 = vld1q_u32(c->h), s1 = vld1q_u32(c->h + 4);
    for (; nb; nb--, p += 64) {
        uint32x4_t a0 = s0, a1 = s1;
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48)));
        for (int i = 0; i < 16; i++) {   // four rounds a step
            uint32x4_t wk = vaddq_u32(m0, vld1q_u32(sha_k + 4 * i));
            uint32x4_t t = s0;
            s0 = vsha256hq_u32(s0, s1, wk);
            s1 = vsha256h2q_u32(s1, t, wk);
            uint32x4_t next = i < 12 ? vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3) : m3;
            m0 = m1; m1 = m2; m2 = m3; m3 = next;
        }
        s0 = vaddq_u32(s0, a0);
        s1 = vaddq_u32(s1, a1);
    }
    vst1q_u32(c->h, s0);
    vst1q_u32(c->h + 4, s1);
}
static bool sha256_hw_present(void) {
#if defined(__ARM_FEATURE_SHA2) || defined(__APPLE__)
    return true;   // every arm64 Mac has them
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & (1UL << 6)) != 0;   // HWCAP_SHA2
#else
    return false;
#endif
}
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define SHA_HW 1
__attribute__((target("sha,sse4.1,ssse3")))
static void sha256_blocks_hw(sha256_ctx *c, const uint8_t *p, size_t nb) {
    const __m128i bswap = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    // the instructions want the state as ABEF and CDGH
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)c->h), 0xB1);
    __m128i s1 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i *)(c->h + 4)), 0x1B);
    __m128i s0 = _mm_alignr_epi8(t, s1, 8);
    s1 = _mm_blend_epi16(s1, t, 0xF0);
    for (; nb; nb--, p += 64) {
        __m128i a0 = s0, a1 = s1;
        __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), bswap);
        __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 16)), bswap);
        __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 32)), bswap);
        __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 48)), bswap);
        for (int i = 0; i < 16; i++) {   // four rounds a step
            __m128i wk = _mm_add_epi32(m0, _mm_loadu_si128((const __m128i *)(sha_k + 4 * i)));
            s1 = _mm_sha256rnds2_epu32(s1, s0, wk);
            s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_shuffle_epi32(wk, 0x0E));
            __m128i next = m3;
            if (i < 12)
                next = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(m0, m1),
                                                          _mm_alignr_epi8(m3, m2, 4)), m3);
            m0 = m1; m1 = m2; m2 = m3; m3 = next;
        }
        s0 = _mm_add_epi32(s0, a0);
        s1 = _mm_add_epi32(s1, a1);
    }
    t = _mm_shuffle_epi32(s0, 0x1B);
    s1 = _mm_shuffle_epi32(s1, 0xB1);
    _mm_storeu_si128((__m128i *)c->h, _mm_blend_epi16(t, s1, 0xF0));
    _mm_storeu_si128((__m128i *)(c->h + 4), _mm_alignr_epi8(s1, t, 8));
}
static bool sha256_hw_present(void) {
    unsigned a, b, cx, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &cx, &d) || !(b & (1u << 29))) return false;   // SHA
    return __get_cpuid(1, &a, &b, &cx, &d) && (cx & (1u << 19)) && (cx & (1u << 9));    // SSE4.1, SSSE3
}
#endif

// 0 portable, 1 the CPU's instructions; resolved on first use. Atomic:
// several threads hash at once (the server's decisions, the transcript
// chain), and two first uses may both resolve it, to the same value.
// tests/test_sha256.c sets it.
static _Atomic int sha_backend = -1;

static void sha256_blocks(sha256_ctx *c, const uint8_t *p, size_t nb) {
#ifdef SHA_HW
    if (sha_backend < 0) sha_backend = sha256_hw_present() ? 1 : 0;
    if (sha_backend == 1) { sha256_blocks_hw(c, p, nb); return; }
#endif
    sha256_blocks_portable(c, p, nb);
}

static void sha256_update(sha256_ctx *c, const uint8_t *p, size_t n) {
    c->len += n;
    if (c->n) {   // top up a partly filled block first
        size_t take = 64 - c->n;
        if (take > n) take = n;
        memcpy(c->buf + c->n, p, take);
        c->n += take;
        p += take;
        n -= take;
        if (c->n < 64) return;
        sha256_blocks(c, c->buf, 1);
        c->n = 0;
    }
    if (n >= 64) {   // whole blocks straight from the input
        sha256_blocks(c, p, n / 64);
        p += n / 64 * 64;
        n %= 64;
    }
    if (n) memcpy(c->buf, p, n);
    c->n = n;
}

static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->len * 8;   // captured before padding grows c->len
    uint8_t one = 0x80, zero = 0;
    sha256_update(c, &one, 1);
    while (c->n != 56) sha256_update(c, &zero, 1);
    uint8_t lenb[8];
    for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)(bits >> (56 - i * 8));
    sha256_update(c, lenb, 8);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(c->h[i]);
    }
}

// Hash a whole file to lowercase hex. Returns false if it cannot be read.
bool envelope_file_sha256(const char *path, char hex[65]) {
    FILE *f = plat_fopen(path, "rb");
    if (!f) return false;
    sha256_ctx c;
    sha256_init(&c);
    uint8_t buf[1 << 16];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) sha256_update(&c, buf, r);
    bool ok = !ferror(f);
    fclose(f);
    if (!ok) return false;
    uint8_t d[32];
    sha256_final(&c, d);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2]     = hexd[d[i] >> 4];
        hex[i * 2 + 1] = hexd[d[i] & 15];
    }
    hex[64] = 0;
    return true;
}

bool record_regular_file(const char *path) {
    plat_stat_t st;
    return plat_stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

bool record_regular_file_nofollow(const char *path) {
    plat_stat_t st;
    bool is_link = false;
    return plat_stat_nofollow(path, &st, &is_link) == 0 && !is_link && S_ISREG(st.st_mode);
}

bool envelope_cited_sha256(const char *path, char hex[65]) {
    return record_regular_file(path) && envelope_file_sha256(path, hex);
}

bool envelope_cited_regular_sha256(const char *path, char hex[65]) {
    return record_regular_file_nofollow(path) && envelope_file_sha256(path, hex);
}

void envelope_data_sha256_raw(const void *data, size_t n, uint8_t out[32]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, (const uint8_t *)data, n);
    sha256_final(&c, out);
}

void envelope_data_sha256(const void *data, size_t n, char hex[65]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, (const uint8_t *)data, n);
    uint8_t d[32];
    sha256_final(&c, d);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2]     = hexd[d[i] >> 4];
        hex[i * 2 + 1] = hexd[d[i] & 15];
    }
    hex[64] = 0;
}

bool envelope_is_sha256_hex(const char *s) {
    if (!s) return false;
    size_t i = 0;
    for (; i < 64 && s[i]; i++)
        if (hex_digit_value((unsigned char)s[i]) < 0) return false;
    return i == 64 && s[i] == '\0';
}

// R10.34: the escape introducer is '%' (it was a backslash, R6.94, so every
// Windows path printed with its separators doubled). '%' is the one byte that
// must itself escape; a backslash is printable ASCII and prints as typed.
static int format_escaped_byte(unsigned char c, char out[3]) {
    static const char hexd[] = "0123456789ABCDEF";
    if (c == '%' || c < 0x20 || c >= 0x7f) {
        out[0] = '%';
        out[1] = hexd[c >> 4]; out[2] = hexd[c & 15];
        return 3;
    }
    out[0] = (char)c;
    return 1;
}

void envelope_print_safe(FILE *out, const char *s, size_t max_chars,
                         const char *fallback, bool ellipsis) {
    const char *src = s ? s : (fallback ? fallback : "missing");
    size_t i = 0;
    for (; src[i] && (!s || max_chars == 0 || i < max_chars); i++) {
        char esc[3];
        int n = format_escaped_byte((unsigned char)src[i], esc);
        fwrite(esc, 1, (size_t)n, out);
    }
    if (s && ellipsis && max_chars > 0 && src[i]) fputs("...", out);
}

static void copy_safe_str(char *dst, size_t cap, const char *s, const char *fallback) {
    if (!cap) return;
    const char *src = s ? s : (fallback ? fallback : "");
    size_t pos = 0;
    for (size_t i = 0; src[i]; i++) {
        char esc[3];
        int n = format_escaped_byte((unsigned char)src[i], esc);
        if (pos + (size_t)n >= cap) break;
        memcpy(dst + pos, esc, (size_t)n);
        pos += (size_t)n;
    }
    dst[pos] = 0;
}

void envelope_copy_safe(char *dst, size_t cap, const char *s, const char *fallback) {
    copy_safe_str(dst, cap, s, fallback);
}

// ---- notarized inference D1: the transcript writer -------------------------
// The record body is built in memory first because the chain hash covers the
// exact serialized bytes: hash the buffer, then write buffer + chain in one
// pass to a temp file installed by rename, so a failed write never leaves a
// half transcript that could be mistaken for evidence.

typedef struct { char *b; size_t n, cap; bool oom; } tsb;

static void tsb_put(tsb *w, const char *p, size_t n) {
    if (w->oom) return;
    if (n > SIZE_MAX - w->n - 1) { w->oom = true; return; }
    size_t need = w->n + n + 1;
    if (need > w->cap) {
        size_t cap = need <= (SIZE_MAX - 256) / 2
                   ? need * 2 + 256 : need;
        char *nb = realloc(w->b, cap);
        if (!nb) { w->oom = true; return; }
        w->b = nb;
        w->cap = cap;
    }
    memcpy(w->b + w->n, p, n);
    w->n += n;
    w->b[w->n] = 0;
}

static void tsb_fmt(tsb *w, const char *fmt, ...) {
    char tmp[512];
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < 0) { w->oom = true; va_end(ap2); return; }
    if ((size_t)n < sizeof tmp) {
        tsb_put(w, tmp, (size_t)n);
    } else {
        char *big = malloc((size_t)n + 1);
        if (!big) w->oom = true;
        else {
            vsnprintf(big, (size_t)n + 1, fmt, ap2);
            tsb_put(w, big, (size_t)n);
            free(big);
        }
    }
    va_end(ap2);
}

// json_escape needs a caller-sized buffer; escape in bounded chunks so an
// arbitrarily long prompt/output never needs a matching single allocation
// A NUL byte is written as U+FFFD: json_parse refuses \u0000 (a jv string is
// NUL-terminated, see json.c), so a record that spelled it could not be read
// back by --verify at all. The text fields are renderings; the exact output
// bytes are output.bytes_hex, which is what a replay compares.
static void tsb_json_str(tsb *w, const char *s, size_t n) {
    tsb_put(w, "\"", 1);
    char esc[1024];   // worst case 6 bytes out per byte in: 150*6 = 900
    size_t i = 0;
    while (i < n) {
        if (s[i] == 0) {
            tsb_put(w, "\xef\xbf\xbd", 3);
            i++;
            continue;
        }
        size_t take = n - i < 150 ? n - i : 150;
        for (size_t j = 1; j < take; j++)
            if (s[i + j] == 0) { take = j; break; }
        // do not split a UTF-8 sequence across chunks: back off to a
        // boundary unless that would empty the chunk
        while (take > 1 && i + take < n &&
               ((unsigned char)s[i + take] & 0xC0) == 0x80)
            take--;
        size_t m = json_escape(s + i, take, esc, sizeof esc);
        tsb_put(w, esc, m);
        i += take;
    }
    tsb_put(w, "\"", 1);
}

static void tsb_tokens(tsb *w, const int32_t *t, int n) {
    tsb_put(w, "[", 1);
    for (int i = 0; i < n; i++)
        tsb_fmt(w, i ? ",%d" : "%d", (int)t[i]);
    tsb_put(w, "]", 1);
}

static void tsb_hex_str(tsb *w, const char *s, size_t n) {
    static const char hexd[] = "0123456789abcdef";
    char out[512];
    tsb_put(w, "\"", 1);
    for (size_t i = 0; i < n;) {
        size_t take = n - i < sizeof(out) / 2 ? n - i : sizeof(out) / 2;
        for (size_t j = 0; j < take; j++) {
            unsigned char c = (unsigned char)s[i + j];
            out[j * 2] = hexd[c >> 4];
            out[j * 2 + 1] = hexd[c & 15];
        }
        tsb_put(w, out, take * 2);
        i += take;
    }
    tsb_put(w, "\"", 1);
}

const char *envelope_state_word(int state) {
    switch (state) {
    case ENV_CERTIFIED:     return "certified";
    case ENV_OUTSIDE:       return "outside-envelope";
    case ENV_EXPERIMENTAL:  return "experimental";
    case ENV_INDETERMINATE: return "indeterminate";
    default:                return "unclassified";
    }
}

static const char *const SIDECAR_SUFFIXES[] = {
    ".quant.json", ".merge.json", ".train.json", ".context.json",
};

bool record_sidecar(const char *artifact, char *out, size_t cap) {
    bool found = false;
    long long newest = 0;
    char cand[4096];
    for (size_t i = 0; i < sizeof SIDECAR_SUFFIXES / sizeof SIDECAR_SUFFIXES[0]; i++) {
        plat_stat_t st;
        int n = snprintf(cand, sizeof cand, "%s%s", artifact, SIDECAR_SUFFIXES[i]);
        if (n < 0 || (size_t)n >= sizeof cand || (size_t)n >= cap) continue;
        if (plat_stat(cand, &st) != 0) continue;
        if (!found || (long long)st.st_mtime > newest) {
            memcpy(out, cand, (size_t)n + 1);
            newest = (long long)st.st_mtime;
            found = true;
        }
    }
    return found;
}

// A receipt names the model (and adapter) by sha256; when a step on this
// machine made that file, the receipt also links the step's record, so
// --lineage can walk from a served answer back to the publisher's file.
static void tsb_record_link(tsb *w, const char *file) {
    char rec[4096], rsha[65];
    if (!file || !record_sidecar(file, rec, sizeof rec) ||
        !envelope_file_sha256(rec, rsha)) return;
    const char *name = plat_path_base(rec);
    tsb_put(w, ",\"record\":{\"name\":", sizeof ",\"record\":{\"name\":" - 1);
    tsb_json_str(w, name, strlen(name));
    tsb_fmt(w, ",\"sha256\":\"%s\"}", rsha);
}

bool receipt_schema_ok(const char *sv) {
    return sv && (!strcmp(sv, TRANSCRIPT_SCHEMA) || !strcmp(sv, TRANSCRIPT_SCHEMA_V1));
}

const char *receipt_file_name(jv *obj) {
    const char *n = jv_str(jv_get(obj, "name"), NULL);
    return n ? n : plat_path_base(jv_str(jv_get(obj, "path"), ""));
}

static char g_model_src_path[2048], g_model_src[640];

void transcript_model_source(const char *path, const char *source) {
    snprintf(g_model_src_path, sizeof g_model_src_path, "%s", path && source ? path : "");
    snprintf(g_model_src, sizeof g_model_src, "%s", path && source ? source : "");
}

bool transcript_write(const transcript_info *ti) {
    char msha[65] = "", bsha[65] = "", asha[65] = "";
    if (envelope_is_sha256_hex(ti->model_sha256)) {
        memcpy(msha, ti->model_sha256, 65);
    } else if (!envelope_file_sha256(ti->model_path, msha)) {
        fputs("error: transcript: cannot hash model ", stderr);
        envelope_print_safe(stderr, ti->model_path, 0, "?", false);
        fputc('\n', stderr);
        return false;
    }
    if (envelope_is_sha256_hex(ti->binary_sha256)) {
        memcpy(bsha, ti->binary_sha256, 65);
    } else if (!ti->executable_path ||
               !envelope_file_sha256(ti->executable_path, bsha)) {
        fprintf(stderr, "error: transcript: cannot hash runner executable\n");
        return false;
    }
    if (ti->adapter_path && !envelope_file_sha256(ti->adapter_path, asha)) {
        fputs("error: transcript: cannot hash adapter ", stderr);
        envelope_print_safe(stderr, ti->adapter_path, 0, "?", false);
        fputc('\n', stderr);
        return false;
    }
    char utc[32] = "";
    time_t now = time(NULL);
    struct tm g;
#ifdef _WIN32
    gmtime_s(&g, &now);
#else
    gmtime_r(&now, &g);
#endif
    strftime(utc, sizeof utc, "%Y-%m-%dT%H:%M:%SZ", &g);

    tsb w = {0};
    static const char record_head[] =
        "{\"schema_version\":\"" TRANSCRIPT_SCHEMA "\",\"runner\":";
    tsb_put(&w, record_head, sizeof record_head - 1);
    tsb_json_str(&w, ti->runner_version, strlen(ti->runner_version));
    tsb_fmt(&w, ",\"build\":{\"binary_sha256\":\"%s\",\"compiler\":",
            bsha);
    tsb_json_str(&w, ti->compiler, strlen(ti->compiler));
    tsb_put(&w, ",\"os\":", sizeof ",\"os\":" - 1);
    tsb_json_str(&w, ti->os, strlen(ti->os));
    tsb_put(&w, ",\"arch\":", sizeof ",\"arch\":" - 1);
    tsb_json_str(&w, ti->arch, strlen(ti->arch));
    if (ti->build_flavor) {
        tsb_put(&w, ",\"flavor\":", sizeof ",\"flavor\":" - 1);
        tsb_json_str(&w, ti->build_flavor, strlen(ti->build_flavor));
    }
    tsb_put(&w, "},\"profile\":{\"device\":",
            sizeof "},\"profile\":{\"device\":" - 1);
    tsb_json_str(&w, ti->device, strlen(ti->device));
    tsb_fmt(&w, ",\"gpu\":%s,\"gpu_layers\":%d,\"threads\":%d,"
                "\"ctx\":%d,\"kv\":\"%s\",\"batch\":%d",
            ti->gpu ? "true" : "false", ti->gpu_layers, ti->threads,
            ti->n_ctx, ti->kv_f32 ? "f32" : ti->kv_fp4 ? "fp4" : ti->kv_split ? "k8v4" : ti->kv_q8 ? "q8" : "f16",
            ti->n_batch);
    // the CUDA prompt window, which picks the route of a prompt's last
    // partial tile: --verify rebuilds the instance at it
    if (ti->gpu_window > 0) tsb_fmt(&w, ",\"gpu_window\":%d", ti->gpu_window);
    // the arithmetic routes the CUDA instance ran with (gpu.h GR_*), which
    // --verify pins: "reference" or route names, never free text
    if (ti->gpu_route) tsb_fmt(&w, ",\"gpu_route\":\"%s\"", ti->gpu_route);
    if (ti->route_json) {
        tsb_put(&w, ",\"route\":", sizeof ",\"route\":" - 1);
        tsb_put(&w, ti->route_json, strlen(ti->route_json));
    }
    tsb_put(&w, "},", 2);
    const char *mname = plat_path_base(ti->model_path);
    tsb_put(&w, "\"model\":{\"name\":", sizeof "\"model\":{\"name\":" - 1);
    tsb_json_str(&w, mname, strlen(mname));
    tsb_fmt(&w, ",\"sha256\":\"%s\"", msha);
    if (g_model_src[0] && !strcmp(ti->model_path, g_model_src_path)) {
        tsb_put(&w, ",\"source\":", sizeof ",\"source\":" - 1);
        tsb_json_str(&w, g_model_src, strlen(g_model_src));
    }
    tsb_record_link(&w, ti->model_path);
    tsb_put(&w, "},", 2);
    if (ti->envelope_known) {
        // the sidecar the verdict came from, by digest; null when there is
        // none (unclassified) or it can no longer be read
        char esha[65] = "";
        size_t ml = strlen(ti->model_path);
        char *side = malloc(ml + sizeof ".envelope.json");
        if (side) {
            memcpy(side, ti->model_path, ml);
            memcpy(side + ml, ".envelope.json", sizeof ".envelope.json");
            if (ti->envelope_state == ENV_UNCLASSIFIED ||
                !envelope_file_sha256(side, esha))
                esha[0] = 0;
            free(side);
        }
        tsb_fmt(&w, "\"envelope\":{\"verdict\":\"%s\",\"manifest_sha256\":",
                envelope_state_word(ti->envelope_state));
        if (esha[0]) tsb_fmt(&w, "\"%s\"},", esha);
        else         tsb_put(&w, "null},", 6);
    }
    if (ti->adapter_path) {
        const char *aname = plat_path_base(ti->adapter_path);
        tsb_put(&w, "\"adapter\":{\"name\":", sizeof "\"adapter\":{\"name\":" - 1);
        tsb_json_str(&w, aname, strlen(aname));
        tsb_fmt(&w, ",\"sha256\":\"%s\",\"scale\":%g", asha,
                (double)ti->adapter_scale);
        tsb_record_link(&w, ti->adapter_path);
        tsb_put(&w, "},", 2);
    } else {
        tsb_put(&w, "\"adapter\":null,", 15);
    }
    // Keep the numeric field for existing readers, but replay from the exact
    // decimal spelling.  JSON numbers are arbitrary precision on the wire;
    // Runner's compact JSON AST stores them as doubles, which cannot preserve
    // every uint64_t seed accepted by -s.
    tsb_fmt(&w, "\"config\":{\"seed\":%llu,\"seed_u64\":\"%llu\","
                "\"temp\":%g,\"top_k\":%d,"
                "\"top_p\":%g,\"min_p\":%g,\"repeat_penalty\":%g,"
                "\"n_predict\":%d,\"template\":",
            (unsigned long long)ti->seed, (unsigned long long)ti->seed,
            (double)ti->temp, ti->top_k,
            (double)ti->top_p, (double)ti->min_p,
            (double)ti->repeat_penalty, ti->n_predict);
    const char *tn = ti->template_name ? ti->template_name : "raw";
    tsb_json_str(&w, tn, strlen(tn));
    tsb_fmt(&w, ",\"bos\":%s},", ti->bos ? "true" : "false");
    if (ti->model_sig_json) {
        tsb_put(&w, "\"model_signature\":", 18);
        tsb_put(&w, ti->model_sig_json, strlen(ti->model_sig_json));
        tsb_put(&w, ",", 1);
    }
    if (ti->adapter_sig_json && ti->adapter_path) {
        tsb_put(&w, "\"adapter_signature\":", 20);
        tsb_put(&w, ti->adapter_sig_json, strlen(ti->adapter_sig_json));
        tsb_put(&w, ",", 1);
    }
    if (ti->spec_source) {
        tsb_put(&w, "\"speculation\":{\"source\":", 24);
        tsb_json_str(&w, ti->spec_source, strlen(ti->spec_source));
        if (ti->spec_default) tsb_put(&w, ",\"default\":true", 15);
        tsb_fmt(&w, ",\"rounds\":%d,\"drafted\":%d,\"accepted\":%d,"
                    "\"lookup_drafted\":%d,\"lookup_accepted\":%d},",
                ti->spec_rounds, ti->spec_drafted, ti->spec_accepted,
                ti->spec_lk_drafted, ti->spec_lk_accepted);
    }
    if (ti->serve_json) {
        tsb_put(&w, "\"serve\":", 8);
        tsb_put(&w, ti->serve_json, strlen(ti->serve_json));
        tsb_put(&w, ",", 1);
    }
    if (ti->constraints_json) {
        tsb_put(&w, "\"constraints\":", 14);
        tsb_put(&w, ti->constraints_json, strlen(ti->constraints_json));
        tsb_put(&w, ",", 1);
    }
    if (ti->watermark_json) {
        tsb_put(&w, "\"watermark\":", 12);
        tsb_put(&w, ti->watermark_json, strlen(ti->watermark_json));
        tsb_put(&w, ",", 1);
    }
    if (ti->tool_calls_json) {
        tsb_put(&w, "\"tool_calls\":", 13);
        tsb_put(&w, ti->tool_calls_json, strlen(ti->tool_calls_json));
        tsb_put(&w, ",", 1);
    }
    if (ti->tool_results_json) {
        tsb_put(&w, "\"tool_results\":", 15);
        tsb_put(&w, ti->tool_results_json, strlen(ti->tool_results_json));
        tsb_put(&w, ",", 1);
    }
    tsb_fmt(&w, "\"generated_utc\":\"%s\",", utc);
    tsb_put(&w, "\"prompt\":{\"text\":", 17);
    tsb_json_str(&w, ti->prompt_text, strlen(ti->prompt_text));
    tsb_put(&w, ",\"tokens\":", 10);
    tsb_tokens(&w, ti->prompt_tokens, ti->n_prompt);
    tsb_put(&w, "},", 2);
    tsb_put(&w, "\"output\":{\"text\":", 17);
    tsb_json_str(&w, ti->output_text ? ti->output_text : "",
                 ti->output_text_len);
    tsb_put(&w, ",\"bytes_hex\":", 13);
    tsb_hex_str(&w, ti->output_text ? ti->output_text : "",
                ti->output_text_len);
    tsb_put(&w, ",\"tokens\":", 10);
    tsb_tokens(&w, ti->output_tokens, ti->n_output);
    tsb_fmt(&w, ",\"n\":%d,\"finish\":\"%s\"}", ti->n_output,
            ti->hit_stop ? "stop" : "length");
    if (w.oom) {
        free(w.b);
        fprintf(stderr, "error: transcript: out of memory\n");
        return false;
    }
    char chain[65];
    envelope_data_sha256(w.b, w.n, chain);
    if (ti->chain_out) memcpy(ti->chain_out, chain, 65);

    size_t tl = strlen(ti->out_path) + 64;
    char *tmp = malloc(tl);
    if (!tmp) { free(w.b); return false; }
    bool made = false;
    FILE *f = plat_fopen_partial(ti->out_path, "partial", tmp, tl, &made);
    bool ok = f != NULL;
    if (ok) {
        // The chain object closes the record; a signature, when a key was
        // given, is appended INSIDE the object after the chain and covers
        // every byte before its own key, chain included, so a verifier
        // checks it with the file bytes alone (like the chain hash).
        char prev[65];
        if (envelope_is_sha256_hex(ti->prev_hash))
            memcpy(prev, ti->prev_hash, 65);
        else
            snprintf(prev, sizeof prev, "%064d", 0);
        ok = fwrite(w.b, 1, w.n, f) == w.n &&
             fprintf(f, ",\"chain\":{\"algo\":\"sha256\",\"prev\":"
                     "\"%s\",\"hash\":\"%s\"}", prev, chain) > 0;
        if (ok && ti->sign_key_path) {
            signkey k;
            uint8_t sig[SIGN_SIG_MAX];
            if (!signkey_load(ti->sign_key_path, &k)) {
                fputs("error: transcript: cannot load signing key ", stderr);
                envelope_print_safe(stderr, ti->sign_key_path, 0, "?", false);
                fputc('\n', stderr);
                ok = false;
            } else {
                // sign the bytes written so far: re-read is avoided by
                // rebuilding them exactly (body + chain object)
                // 33 + 64 + 10 + 64 + 2 = 173 bytes; sized with room so a
                // truncated span can never be what gets signed
                char chain_obj[256];
                int cl = snprintf(chain_obj, sizeof chain_obj,
                                  ",\"chain\":{\"algo\":\"sha256\",\"prev\":"
                                  "\"%s\",\"hash\":\"%s\"}", prev, chain);
                // a truncated chain object is not signed: the verdict set
                // here used to be overwritten by the signing call below
                if (cl < 0 || cl >= (int)sizeof chain_obj) ok = false;
                else {
                    size_t sn = w.n + (size_t)cl;
                    uint8_t *signed_bytes = malloc(sn);
                    if (!signed_bytes) ok = false;
                    else {
                        memcpy(signed_bytes, w.b, w.n);
                        memcpy(signed_bytes + w.n, chain_obj, (size_t)cl);
                        ok = signkey_sign(&k, sig, signed_bytes, sn);
                        free(signed_bytes);
                    }
                }
                if (ok) {
                    char *pkh = malloc(k.pk_n * 2 + 1), *sigh = malloc(k.sig_n * 2 + 1);
                    if (!pkh || !sigh) ok = false;
                    else {
                        bytes_to_hex(k.pk, k.pk_n, pkh);
                        bytes_to_hex(sig, k.sig_n, sigh);
                        ok = fprintf(f, ",\"signature\":{\"algo\":\"%s\","
                                     "\"public_key\":\"%s\",\"sig\":\"%s\"}",
                                     k.algo, pkh, sigh) > 0;
                    }
                    free(pkh); free(sigh);
                }
            }
            memset(&k, 0, sizeof k);
        }
        if (ok) ok = fputs("}\n", f) >= 0;
        ok = (fclose(f) == 0) && ok;
    }
    // plat_replace_file, not rename: on Windows rename refuses an existing
    // destination, so recording to the same path twice failed with
    // "failed writing" while the .partial held a complete receipt
    if (ok) ok = plat_replace_file(tmp, ti->out_path);
    if (!ok) {
        if (made) plat_remove(tmp);
        fputs("error: transcript: failed writing ", stderr);
        envelope_print_safe(stderr, ti->out_path, 0, "?", false);
        fputc('\n', stderr);
    }
    free(tmp);
    free(w.b);
    return ok;
}


// ---- receipt signing keys and signature check -------------------------------

static bool hex_to_bytes(const char *h, size_t nh, uint8_t *out, size_t n) {
    if (!h || nh != 2 * n) return false;
    for (size_t i = 0; i < n; i++) {
        int hi = -1, lo = -1;
        char a = h[2 * i], b = h[2 * i + 1];
        hi = a >= '0' && a <= '9' ? a - '0' : a >= 'a' && a <= 'f' ? a - 'a' + 10
           : a >= 'A' && a <= 'F' ? a - 'A' + 10 : -1;
        lo = b >= '0' && b <= '9' ? b - '0' : b >= 'a' && b <= 'f' ? b - 'a' + 10
           : b >= 'A' && b <= 'F' ? b - 'A' + 10 : -1;
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)(hi * 16 + lo);
    }
    return true;
}

static void bytes_to_hex(const uint8_t *b, size_t n, char *out) {
    static const char hexd[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[i * 2] = hexd[b[i] >> 4];
        out[i * 2 + 1] = hexd[b[i] & 15];
    }
    out[n * 2] = 0;
}

bool sign_algo_known(const char *algo) {
    return algo && (strcmp(algo, SIGN_ALGO_ED25519) == 0 ||
                    strcmp(algo, SIGN_ALGO_MLDSA44) == 0);
}

// Derive a key pair from the seed under `algo`; false for an unknown algo.
static bool signkey_derive(signkey *k, const char *algo, const uint8_t seed[32]) {
    memset(k, 0, sizeof *k);
    if (strcmp(algo, SIGN_ALGO_ED25519) == 0) {
        k->algo = SIGN_ALGO_ED25519;
        k->pk_n = 32; k->sk_n = 64; k->sig_n = 64;
        ed25519_keypair(k->pk, k->sk, seed);
        return true;
    }
    if (strcmp(algo, SIGN_ALGO_MLDSA44) == 0) {
        k->algo = SIGN_ALGO_MLDSA44;
        k->pk_n = MLDSA44_PUBLICKEYBYTES; k->sk_n = MLDSA44_SECRETKEYBYTES;
        k->sig_n = MLDSA44_BYTES;
        mldsa44_keypair(k->pk, k->sk, seed);
        return true;
    }
    return false;
}

bool signkey_sign(const signkey *k, uint8_t *sig, const void *m, size_t n) {
    if (strcmp(k->algo, SIGN_ALGO_ED25519) == 0) return ed25519_sign(sig, m, n, k->sk);
    if (strcmp(k->algo, SIGN_ALGO_MLDSA44) == 0) return mldsa44_sign(sig, m, n, k->sk);
    return false;
}

bool signkey_write(const char *path, const char *algo, const uint8_t seed[32],
                   char pub_hex[SIGN_PUBHEX_CAP], bool *exists) {
    if (exists) *exists = false;
    signkey k;
    if (!signkey_derive(&k, algo, seed)) return false;
    char seed_hex[65];
    bytes_to_hex(seed, 32, seed_hex);
    bytes_to_hex(k.pk, k.pk_n, pub_hex);
    // The file holds the seed, so it is its owner's alone: created with mode
    // 0600, which a umask can only narrow. And it is created, never replaced:
    // O_EXCL refuses a path that holds anything, so a second keygen cannot
    // silently retire the key a record chain was signed with. A failed write
    // removes only the file this call made.
    int fd = plat_open(path, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, 0600);
    if (exists) *exists = fd < 0 && errno == EEXIST;
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
    if (fd >= 0 && !f) close(fd);
    bool ok = f != NULL;
    if (ok) {
        ok = fprintf(f, "{\"schema_version\":\"xyntetik.runner.signkey.v1\","
                     "\"algo\":\"%s\",\"seed\":\"%s\",\"public_key\":\"%s\"}\n",
                     k.algo, seed_hex, pub_hex) > 0;
        ok = (fclose(f) == 0) && ok;
    }
    if (!ok && fd >= 0) plat_remove(path);
    memset(&k, 0, sizeof k);
    memset(seed_hex, 0, sizeof seed_hex);
    return ok;
}

bool signkey_load(const char *path, signkey *k) {
    FILE *f = plat_fopen(path, "rb");
    if (!f) return false;
    // seed (64 hex) + an ML-DSA-44 public key (2624 hex) + framing
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    jv *j = json_parse(buf, n);
    if (!j) return false;
    const char *sv = jv_str(jv_get(j, "schema_version"), "");
    const char *algo = jv_str(jv_get(j, "algo"), "");
    const char *seed_hex = jv_str(jv_get(j, "seed"), NULL);
    uint8_t seed[32];
    bool ok = strcmp(sv, "xyntetik.runner.signkey.v1") == 0 && seed_hex &&
              hex_to_bytes(seed_hex, strlen(seed_hex), seed, 32) &&
              signkey_derive(k, algo, seed);
    if (ok) {
        // a public_key field that disagrees with the seed is a corrupted file
        const char *pub_hex = jv_str(jv_get(j, "public_key"), NULL);
        uint8_t want[SIGN_PK_MAX];
        if (pub_hex && (strlen(pub_hex) != k->pk_n * 2 ||
                        !hex_to_bytes(pub_hex, strlen(pub_hex), want, k->pk_n) ||
                        memcmp(want, k->pk, k->pk_n) != 0))
            ok = false;
    }
    if (!ok) memset(k, 0, sizeof *k);
    memset(seed, 0, sizeof seed);
    memset(buf, 0, sizeof buf);
    jv_free(j);
    return ok;
}

// A signed record ends with its signature object and the closing brace. Bytes
// after the signature are covered by nothing, and a JSON key that the signed
// part does not hold reads as the record's own: `"model_signature"` or
// `"tool_calls"` appended there came back from --verify as VERIFIED, signed
// (R6.68.61). The rule lived in --check-record and the lineage walker only;
// it is part of the check itself now, so every reader of a signed record has
// it: a record with anything after its signature is RSIG_BAD.
static const char *find_last_signature_key(const char *buf, size_t n) {
    static const char needle[] = ",\"signature\"";
    const size_t klen = sizeof needle - 1;
    if (!buf || n < klen) return NULL;
    for (size_t i = n - klen + 1; i > 0; i--) {
        if (memcmp(buf + i - 1, needle, klen) == 0) return buf + i - 1;
    }
    return NULL;
}

static bool record_tail_clean_at(const char *sig, const char *buf, size_t n) {
    if (!sig || sig < buf || (size_t)(sig - buf) >= n) return false;
    const char *end = buf + n;
    const char *close = memchr(sig, '}', (size_t)(end - sig));   // its values are hex and a name, never braces
    if (!close) return false;
    const char *q = close + 1;
    while (q < end && (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t')) q++;
    if (q == end || *q != '}') return false;
    for (q++; q < end; q++)
        if (!(*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t')) return false;
    return true;
}

receipt_sig_state receipt_signature_check(const char *rec, size_t n, char pub_hex[SIGN_PUBHEX_CAP]) {
    if (!rec) return RSIG_MALFORMED;
    if (pub_hex) pub_hex[0] = 0;
    if (memchr(rec, '\0', n)) return RSIG_MALFORMED;
    // the signed span ends at the LAST `,"signature"` key (the record's own
    // JSON strings are escaped, so the key cannot appear inside a value)
    const char *pos = find_last_signature_key(rec, n);
    if (!pos) return RSIG_NONE;
    if (!record_tail_clean_at(pos, rec, n)) return RSIG_BAD;
    jv *j = json_parse(rec, n);
    if (!j) return RSIG_MALFORMED;
    jv *sg = jv_get(j, "signature");
    const char *algo = jv_str(jv_get(sg, "algo"), "");
    const char *pk_hex = jv_str(jv_get(sg, "public_key"), NULL);
    const char *sig_hex = jv_str(jv_get(sg, "sig"), NULL);
    size_t pk_n = 0, sig_n = 0;
    if (strcmp(algo, SIGN_ALGO_ED25519) == 0) { pk_n = 32; sig_n = 64; }
    else if (strcmp(algo, SIGN_ALGO_MLDSA44) == 0) { pk_n = MLDSA44_PUBLICKEYBYTES; sig_n = MLDSA44_BYTES; }
    uint8_t pk[SIGN_PK_MAX], sig[SIGN_SIG_MAX];
    if (!sg || pk_n == 0 || !pk_hex || !sig_hex ||
        strlen(pk_hex) != pk_n * 2 || strlen(sig_hex) != sig_n * 2 ||
        !hex_to_bytes(pk_hex, strlen(pk_hex), pk, pk_n) ||
        !hex_to_bytes(sig_hex, strlen(sig_hex), sig, sig_n)) {
        jv_free(j);
        return RSIG_MALFORMED;
    }
    bool ok = pk_n == 32 ? ed25519_verify(sig, rec, (size_t)(pos - rec), pk)
                         : mldsa44_verify(sig, rec, (size_t)(pos - rec), pk);
    if (ok && pub_hex) memcpy(pub_hex, pk_hex, pk_n * 2 + 1);
    jv_free(j);
    return ok ? RSIG_OK : RSIG_BAD;
}

// Case-insensitive hex-string equality (a manifest sha may be written in any
// case; hashes from Python's hexdigest are lowercase).
static bool hex_eq_ci(const char *a, const char *b) {
    for (;; a++, b++) {
        char ca = *a, cb = *b;
        if (ca >= 'A' && ca <= 'F') ca += 32;
        if (cb >= 'A' && cb <= 'F') cb += 32;
        if (ca != cb) return false;
        if (!ca) return true;
    }
}

// Trust check tying a sidecar to THE file loaded (Unit 7). A manifest resolves
// on (runtime.version, backend) only; nothing else proves the sidecar belongs
// beside THIS artifact, so a misplaced or stale sidecar for another model would
// otherwise be trusted. When the manifest carries `artifact.sha256`, hash the
// loaded file and require a match before any verdict is applied.
//   returns true   -> no sha in the manifest (back-compat, unchanged behavior),
//                     or it matches: proceed to classify.
//   returns false  -> the manifest names a DIFFERENT artifact (or the file
//                     cannot be hashed to confirm identity): the sidecar is
//                     unusable here and must be treated as INDETERMINATE, never
//                     enforced. `out` carries the reason.
static bool sidecar_matches_artifact(jv *m, const char *model_path,
                                     char *out, int cap) {
    const char *want = jv_str(jv_get(jv_get(m, "artifact"), "sha256"), "");
    if (!want[0]) return true;   // no sha declared: hash nothing, behave as before
    if (!envelope_is_sha256_hex(want)) {
        snprintf(out, (size_t)cap,
                 "envelope: sidecar artifact.sha256 is malformed — ignored");
        return false;
    }
    char have[65];
    if (!envelope_file_sha256(model_path, have)) {
        snprintf(out, (size_t)cap,
                 "envelope: could not hash this artifact to verify the sidecar "
                 "— ignored");
        return false;
    }
    if (!hex_eq_ci(have, want)) {
        snprintf(out, (size_t)cap,
                 "envelope: sidecar sha does not match this artifact — ignored");
        return false;
    }
    return true;
}

// Read the whole sidecar into a heap buffer. Manifests are small (a few KB);
// cap the read so a hostile/huge sidecar cannot exhaust memory.
#define ENV_MAX_BYTES (1 << 20)

static char *read_sidecar(const char *model_path, size_t *n_out) {
    size_t plen = strlen(model_path);
    char *path = malloc(plen + sizeof(".envelope.json"));
    if (!path) return NULL;
    memcpy(path, model_path, plen);
    memcpy(path + plen, ".envelope.json", sizeof(".envelope.json"));
    FILE *f = plat_fopen(path, "rb");
    free(path);
    if (!f) return NULL;
    char *buf = malloc(ENV_MAX_BYTES);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, ENV_MAX_BYTES - 1, f);
    fclose(f);
    buf[n] = 0;
    *n_out = n;
    return buf;
}

// Resolve a parsed manifest against this runtime, exact-match. Writes the
// one-line human summary and returns the state. Shared by the report path
// (slice 2) and the enforcing gate (slice 3) so both classify identically.
static int classify(jv *m, const char *runtime_version, const char *backend,
                    char *out, int cap) {
    const char *schema  = jv_str(jv_get(m, "schema_version"), "");
    jv *runtime         = jv_get(m, "runtime");
    const char *m_ver   = jv_str(jv_get(runtime, "version"), "");
    const char *m_back  = jv_str(jv_get(jv_get(runtime, "kernel_set"), "backend"), "");
    const char *verdict = jv_str(jv_get(m, "verdict"), "");

    // The certifier writes runtime.version straight from `--caps`, which is the
    // BARE version ("0.1.19-alpha") — NOT the "runner X" form `--version` prints.
    // An earlier revision here compared against "runner %s", so EVERY real
    // certifier-produced manifest resolved as foreign/indeterminate and never
    // matched its own runtime (the test fixtures used the "runner X" form and
    // masked it). Compare against the bare version, exactly what the manifest and
    // `--caps` carry.
    const char *rv = runtime_version ? runtime_version : "";
    bool ver_match  = m_ver[0]  && !strcmp(m_ver, rv);
    bool back_match = m_back[0] && backend && !strcmp(m_back, backend);

    if (strcmp(schema, "xyntetik.runner.envelope.v1") != 0) {
        // A manifest whose schema we do not understand is not evidence for THIS
        // runner — we cannot judge it, so it is indeterminate (not the same as a
        // measurement that came back inconclusive).
        char sschema[128];
        copy_safe_str(sschema, sizeof sschema, schema[0] ? schema : "(missing)", "(missing)");
        snprintf(out, (size_t)cap,
                 "envelope: manifest schema %s not recognised (indeterminate)",
                 sschema);
        return ENV_INDETERMINATE;
    }
    if (ver_match && back_match) {
        if (!strcmp(verdict, "certified")) {
            snprintf(out, (size_t)cap,
                     "envelope: matches a measured envelope (certified: %s / %s)",
                     rv, backend);
            return ENV_CERTIFIED;
        }
        if (!strcmp(verdict, "outside-envelope")) {
            snprintf(out, (size_t)cap,
                     "envelope: OUTSIDE the measured envelope for %s / %s "
                     "(measured refusal)", rv, backend);
            return ENV_OUTSIDE;
        }
        if (!strcmp(verdict, "experimental")) {
            snprintf(out, (size_t)cap,
                     "envelope: measured for %s / %s, verdict experimental "
                     "(not certified)", rv, backend);
            return ENV_EXPERIMENTAL;
        }
        // Matching runtime but a verdict we do not recognise: we cannot judge it.
        char sverdict[128];
        copy_safe_str(sverdict, sizeof sverdict, verdict[0] ? verdict : "(missing)", "(missing)");
        snprintf(out, (size_t)cap,
                 "envelope: measured for %s / %s but its verdict %s is "
                 "unrecognised (indeterminate)", rv, backend,
                 sverdict);
        return ENV_INDETERMINATE;
    }
    // Exact-match only: a manifest measured on a different version or backend
    // does not describe this configuration — foreign, so indeterminate here.
    char sm_ver[128], sm_back[64];
    copy_safe_str(sm_ver, sizeof sm_ver, m_ver[0] ? m_ver : "(unknown)", "(unknown)");
    copy_safe_str(sm_back, sizeof sm_back, m_back[0] ? m_back : "(unknown)", "(unknown)");
    snprintf(out, (size_t)cap,
             "envelope: measured on %s / %s, not this runtime (%s / %s) "
             "— indeterminate here",
             sm_ver, sm_back,
             rv, backend ? backend : "(unknown)");
    return ENV_INDETERMINATE;
}

// The measured reason behind an outside-envelope verdict is the set of gate
// checks that FAILED — `quality.checks` is a {name: status} object. Fold the
// failing names into a human phrase; fall back to a generic line if the
// certifier recorded no per-check detail.
static void outside_reason(jv *m, char *out, int cap) {
    jv *checks = jv_get(jv_get(m, "quality"), "checks");
    int written = 0;
    if (checks && checks->type == J_OBJ && cap > 0) {
        for (int i = 0; i < checks->n; i++) {
            const char *status = jv_str(checks->items[i], "");
            if (strcmp(status, "fail") != 0) continue;
            // snprintf reports what it WOULD have written, so a truncating
            // call must not be added to the offset: `written` has to stay a
            // real length or the next iteration indexes out of the buffer and
            // the `written == 0` test below reads a lie. Clamp to what landed.
            char skey[128];
            copy_safe_str(skey, sizeof skey, checks->keys[i], "");
            int n = snprintf(out + written, (size_t)(cap - written),
                             "%s%s", written ? ", " : "", skey);
            if (n < 0) break;
            bool truncated = n >= cap - written;
            written += truncated ? cap - written - 1 : n;
            if (truncated) break;            // out of room; stop cleanly
        }
    }
    if (written == 0)
        snprintf(out, (size_t)cap, "the configuration is outside what was measured");
}

static void summary_add(char *out, size_t cap, size_t *off,
                        const char *fmt, ...) {
    if (cap == 0 || *off >= cap - 1) return;
    size_t rem = cap - *off;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out + *off, rem, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    *off += (size_t)n < rem ? (size_t)n : rem - 1;
}

// REPORT-ONLY: append a one-line summary of the manifest's optional
// `tool_calling` block (the reported-only tool-calling axis the certifier
// emits) after whatever classify() wrote into `out`. It is surfaced for the
// operator and NEVER influences the load/gate decision or the resolved
// envelope_state — the load path reads only classify()'s verdict. Emits
// nothing when the manifest carries no `tool_calling` block, or when none of
// its sub-fields are present, so manifests that predate the axis stay silent:
// back-compatible by construction. Only the sub-fields actually present are
// shown; a null sub-block is simply omitted from the line.
static void append_tool_calling(jv *m, char *out, int cap) {
    jv *tc = jv_get(m, "tool_calling");
    if (!tc || tc->type != J_OBJ) return;

    char parts[192];
    size_t p = 0;
    const char *sep = "";

    jv *tr = jv_get(tc, "truncation_recovery");
    if (tr && tr->type == J_OBJ) {
        int passed = 0, total = 0;
        if (jv_int_range(jv_get(tr, "rungs_passed"), 0, INT_MAX, &passed) &&
            jv_int_range(jv_get(tr, "rungs_total"), 0, INT_MAX, &total)) {
            summary_add(parts, sizeof parts, &p, "%struncation %d/%d",
                        sep, passed, total);
            sep = ", ";
        }
    }
    jv *ss = jv_get(tc, "schema_shape");
    if (ss && ss->type == J_OBJ) {
        const char *q = jv_str(jv_get(ss, "held_to_quant"), "");
        if (q[0]) {
            char sq[64];
            copy_safe_str(sq, sizeof sq, q, "");
            summary_add(parts, sizeof parts, &p, "%sschema-shape@%s", sep, sq);
            sep = ", ";
        }
    }
    jv *at = jv_get(tc, "agent_torture");
    if (at && at->type == J_OBJ) {
        const char *g = jv_str(jv_get(at, "gate"), "");
        if (g[0]) {
            char sg[64];
            copy_safe_str(sg, sizeof sg, g, "");
            summary_add(parts, sizeof parts, &p, "%sagent-torture %s", sep, sg);
            sep = ", ";
        }
    }
    jv *nt = jv_get(tc, "native_tool_protocol");
    if (nt && nt->type == J_OBJ) {
        const char *fam = jv_str(jv_get(nt, "tool_family"), "");
        if (fam[0]) {
            bool native = jv_bool(jv_get(nt, "native"), false);
            char sfam[64];
            copy_safe_str(sfam, sizeof sfam, fam, "");
            summary_add(parts, sizeof parts, &p, "%s%s %s", sep,
                        native ? "native" : "non-native", sfam);
            sep = ", ";
        }
    }
    if (p == 0) return;   // block present but no usable sub-fields — stay silent

    // Append as a SECOND line so it never disturbs the classify summary the
    // gate decision is based on; the caller prints the whole buffer with one %s.
    int len = (int)strlen(out);
    int rem = cap > len ? cap - len : 0;
    const char *gate = jv_str(jv_get(tc, "gate"), "");
    if (gate[0]) {
        char sgate[64];
        copy_safe_str(sgate, sizeof sgate, gate, "");
        snprintf(out + len, (size_t)rem,
                 "\nenvelope: tool-calling gate=%s — %s", sgate, parts);
    } else
        snprintf(out + len, (size_t)rem,
                 "\nenvelope: tool-calling — %s", parts);
}

int envelope_report(const char *model_path, const char *runtime_version,
                    const char *backend, char *out, int cap) {
    char sink[1];
    if (!out || cap <= 0) { out = sink; cap = 1; }
    out[0] = 0;
    if (!model_path) return ENV_UNCLASSIFIED;

    size_t n = 0;
    char *text = read_sidecar(model_path, &n);
    if (!text) return ENV_UNCLASSIFIED;

    jv *m = json_parse(text, n);
    free(text);
    if (!m) {
        snprintf(out, (size_t)cap,
                 "envelope: manifest present but unreadable (indeterminate)");
        return ENV_INDETERMINATE;
    }
    // A sidecar that names a different artifact is not evidence for this model.
    if (!sidecar_matches_artifact(m, model_path, out, cap)) {
        jv_free(m);
        return ENV_INDETERMINATE;
    }
    int state = classify(m, runtime_version, backend, out, cap);
    // Reported-only: surface the tool-calling axis when present. Never affects
    // the returned state.
    append_tool_calling(m, out, cap);
    jv_free(m);
    return state;
}

bool envelope_gate(const char *model_path, const char *runtime_version,
                   const char *backend, bool forced,
                   char *msg, int cap, int *out_state) {
    char sink[1];
    if (!msg || cap <= 0) { msg = sink; cap = 1; }
    msg[0] = 0;
    if (out_state) *out_state = ENV_UNCLASSIFIED;
    if (!model_path) return true;

    size_t n = 0;
    char *text = read_sidecar(model_path, &n);
    if (!text) return true;                 // no manifest: nothing to enforce

    jv *m = json_parse(text, n);
    free(text);
    if (!m) {
        // Fail-open the SAFE way: an unreadable manifest is not evidence of a
        // refusal, so it never blocks a load — it is indeterminate, load on.
        snprintf(msg, (size_t)cap,
                 "envelope: manifest present but unreadable (indeterminate)");
        if (out_state) *out_state = ENV_INDETERMINATE;
        return true;
    }

    // A sidecar whose artifact.sha256 does not match the loaded file is NOT
    // this model's manifest: its verdict must have no effect. Treat it like any
    // other unusable sidecar — indeterminate, fail-open, never a refusal.
    if (!sidecar_matches_artifact(m, model_path, msg, cap)) {
        if (out_state) *out_state = ENV_INDETERMINATE;
        jv_free(m);
        return true;
    }

    char summary[256];
    int state = classify(m, runtime_version, backend, summary, sizeof summary);
    if (out_state) *out_state = state;

    bool allow = true;
    if (state == ENV_OUTSIDE) {
        char reason[192];
        outside_reason(m, reason, sizeof reason);
        if (forced) {
            snprintf(msg, (size_t)cap,
                     "envelope: WARNING --force-uncertified: loading despite an "
                     "OUTSIDE-envelope verdict (%s)", reason);
        } else {
            snprintf(msg, (size_t)cap,
                     "envelope: refusing to load — OUTSIDE the measured envelope "
                     "(%s). Override with --force-uncertified.", reason);
            allow = false;
        }
    } else {
        // certified / experimental / indeterminate: informational banner
        // (never blocks). UNCLASSIFIED already returned above with an empty msg.
        snprintf(msg, (size_t)cap, "%s", summary);
    }

    // Reported-only: append the tool-calling axis summary to whatever banner
    // was chosen above. This is surfaced for the operator and NEVER changes the
    // load decision already made in `allow` (including the OUTSIDE refusal).
    append_tool_calling(m, msg, cap);

    jv_free(m);
    return allow;
}


// ---- generic signed records (R14.6) ---------------------------------------
//
// Any JSON object file can carry the transcript's chain and signature: the
// body (everything before the closing brace) is hashed, the chain object
// names the previous record's hash, and the signature covers body + chain.
// receipt_signature_check verifies it exactly as it verifies a transcript,
// so a delegation receipt, an adaptation run record or a promotion record
// is checked by the same code path a notarized run is. The record is
// replaced atomically; a failure leaves the original untouched.

static char *record_read(const char *path, size_t *n_out) {
    if (!record_regular_file(path)) return NULL;
    FILE *f = plat_fopen(path, "rb");
    if (!f) return NULL;
    uint64_t fsz = 0;
    if (!plat_file_size(f, &fsz) || fsz > (64u << 20)) { fclose(f); return NULL; }
    size_t cap = (size_t)fsz + 1;
    char *buf = malloc(cap);
    if (!buf) { fclose(f); return NULL; }
    size_t n = 0, r;
    while (n < cap - 1 && (r = fread(buf + n, 1, cap - 1 - n, f)) > 0) n += r;
    bool extra = (fgetc(f) != EOF) || ferror(f) != 0;
    fclose(f);
    if (extra) { free(buf); return NULL; }
    buf[n] = 0;
    *n_out = n;
    return buf;
}

// the chain hash of a signed record, or "" when it has none
bool record_chain_hash(const char *path, char hex[65]) {
    hex[0] = 0;
    size_t n = 0;
    char *buf = record_read(path, &n);
    if (!buf) return false;
    jv *j = json_parse(buf, n);
    const char *h = j ? jv_str(jv_get(jv_get(j, "chain"), "hash"), NULL) : NULL;
    bool ok = envelope_is_sha256_hex(h);
    if (ok) memcpy(hex, h, 65);
    jv_free(j);
    free(buf);
    return ok;
}

static void record_sign_err(const char *path, const char *msg) {
    fputs("error: sign-record: ", stderr);
    envelope_print_safe(stderr, path, 0, "?", false);
    fputs(msg, stderr);
    fputc('\n', stderr);
}

bool record_sign(const char *path, const char *sign_key_path, const char *prev_path) {
    size_t n = 0;
    char *buf = record_read(path, &n);
    if (!buf) {
        fputs("error: sign-record: cannot read ", stderr);
        envelope_print_safe(stderr, path, 0, "?", false);
        fputc('\n', stderr);
        return false;
    }
    // an already-signed record is refused: signing twice would bury the
    // first signature inside a body the second one covers
    jv *j = json_parse(buf, n);
    if (!j || j->type != J_OBJ) {
        record_sign_err(path, " is not a JSON object");
        jv_free(j); free(buf);
        return false;
    }
    if (jv_get(j, "signature") || jv_get(j, "chain")) {
        record_sign_err(path, " already carries a chain or signature");
        jv_free(j); free(buf);
        return false;
    }
    jv_free(j);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' ||
                     buf[n - 1] == '\t')) n--;
    if (n < 2 || buf[n - 1] != '}') {
        record_sign_err(path, " does not end in a closing brace");
        free(buf);
        return false;
    }
    size_t body_n = n - 1;   // everything before the closing brace
    size_t tail_n = body_n;
    while (tail_n > 0 && (buf[tail_n - 1] == '\n' || buf[tail_n - 1] == '\r' ||
                          buf[tail_n - 1] == ' ' || buf[tail_n - 1] == '\t')) tail_n--;
    if (tail_n == 0 || buf[tail_n - 1] == '{') {
        record_sign_err(path, " is an empty object; nothing to sign");
        free(buf);
        return false;
    }
    char prev[65] = "";
    if (prev_path && !record_chain_hash(prev_path, prev)) {
        record_sign_err(prev_path, " carries no valid chain.hash to link to");
        free(buf);
        return false;
    }
    char chain[65];
    envelope_data_sha256(buf, body_n, chain);
    char chain_obj[256];
    int cl = snprintf(chain_obj, sizeof chain_obj,
                      ",\"chain\":{\"algo\":\"sha256\",\"prev\":\"%s\",\"hash\":\"%s\"}",
                      prev, chain);
    if (cl < 0 || cl >= (int)sizeof chain_obj) { free(buf); return false; }
    signkey k;
    if (!signkey_load(sign_key_path, &k)) {
        fputs("error: sign-record: cannot load signing key ", stderr);
        envelope_print_safe(stderr, sign_key_path, 0, "?", false);
        fputc('\n', stderr);
        free(buf);
        return false;
    }
    size_t sn = body_n + (size_t)cl;
    uint8_t *signed_bytes = malloc(sn);
    uint8_t sig[SIGN_SIG_MAX];
    bool ok = signed_bytes != NULL;
    if (ok) {
        memcpy(signed_bytes, buf, body_n);
        memcpy(signed_bytes + body_n, chain_obj, (size_t)cl);
        ok = signkey_sign(&k, sig, signed_bytes, sn);
    }
    free(signed_bytes);
    char *pkh = ok ? malloc(k.pk_n * 2 + 1) : NULL;
    char *sigh = ok ? malloc(k.sig_n * 2 + 1) : NULL;
    if (ok && (!pkh || !sigh)) ok = false;
    char tmp_path[4200];
    bool made = false;
    if (ok) {
        bytes_to_hex(k.pk, k.pk_n, pkh);
        bytes_to_hex(sig, k.sig_n, sigh);
    }
    FILE *f = ok ? plat_fopen_partial(path, "partial", tmp_path, sizeof tmp_path, &made) : NULL;
    if (ok && !f) ok = false;
    if (ok) {
        ok = fwrite(buf, 1, body_n, f) == body_n &&
             fwrite(chain_obj, 1, (size_t)cl, f) == (size_t)cl &&
             fprintf(f, ",\"signature\":{\"algo\":\"%s\",\"public_key\":\"%s\",\"sig\":\"%s\"}}\n",
                     k.algo, pkh, sigh) > 0;
        ok = (fclose(f) == 0) && ok;
        if (ok) ok = plat_replace_file(tmp_path, path);
        if (!ok && made) plat_remove(tmp_path);
    }
    memset(&k, 0, sizeof k);
    free(pkh); free(sigh); free(buf);
    if (!ok) {
        fputs("error: sign-record: cannot write ", stderr);
        envelope_print_safe(stderr, path, 0, "?", false);
        fputc('\n', stderr);
    }
    return ok;
}

int record_signature_state(const char *path, const char *trust_hex,
                           char pub_out[SIGN_PUBHEX_CAP]) {
    pub_out[0] = 0;
    size_t n = 0;
    char *buf = record_read(path, &n);
    if (!buf) return 2;
    receipt_sig_state st = receipt_signature_check(buf, n, pub_out);
    free(buf);
    if (st == RSIG_NONE) return 1;
    if (st != RSIG_OK) return 2;
    if (trust_hex && *trust_hex && strcmp(trust_hex, pub_out) != 0) return 2;
    return 0;
}

// 0: signed and the signature verifies (and matches trust_hex when given);
// 1: unsigned; 2: bad or malformed signature, or another key than trusted
int record_check(const char *path, const char *trust_hex) {
    size_t n = 0;
    char *buf = record_read(path, &n);
    if (!buf) {
        fputs("UNVERIFIABLE: cannot read ", stdout);
        envelope_print_safe(stdout, path, 0, "?", false);
        putchar('\n');
        return 2;
    }
    char pub[SIGN_PUBHEX_CAP] = "";
    receipt_sig_state st = receipt_signature_check(buf, n, pub);
    bool tail_ok = memchr(buf, '\0', n) != NULL ||
                   record_tail_clean_at(find_last_signature_key(buf, n), buf, n);
    char chain[65] = "";
    record_chain_hash(path, chain);
    free(buf);
    if (st == RSIG_NONE) {
        fputs("UNSIGNED: ", stdout);
        envelope_print_safe(stdout, path, 0, "?", false);
        putchar('\n');
        return 1;
    }
    if (st != RSIG_OK) {
        fputs("BAD SIGNATURE: ", stdout);
        envelope_print_safe(stdout, path, 0, "?", false);
        fputs(tail_ok ? "\n" : " carries bytes after its signature\n", stdout);
        return 2;
    }
    if (trust_hex && *trust_hex && strcmp(trust_hex, pub) != 0) {
        fputs("UNTRUSTED KEY: ", stdout);
        envelope_print_safe(stdout, path, 0, "?", false);
        fputs(" signed by ", stdout);
        envelope_print_safe(stdout, pub, 0, "?", false);
        fputs(", expected ", stdout);
        envelope_print_safe(stdout, trust_hex, 0, "?", false);
        putchar('\n');
        return 2;
    }
    fputs("OK: ", stdout);
    envelope_print_safe(stdout, path, 0, "?", false);
    fputs(" signed by ", stdout);
    envelope_print_safe(stdout, pub, 0, "?", false);
    fputs(" chain ", stdout);
    envelope_print_safe(stdout, chain, 0, "", false);
    putchar('\n');
    return 0;
}
