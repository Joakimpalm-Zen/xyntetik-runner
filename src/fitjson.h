// fitjson.h: the one JSON object `runner --info fit --format json` writes
// (schema xyntetik.runner.fit.v1, MANUAL "Fit check as JSON"; R10.32).
//
// The object is built in memory and written whole, so stdout holds exactly one
// object or nothing. The header needs libc alone: inkling2_model.o includes it,
// and the test programs that link that object do not all link json.o, so its
// buffer and string escaping are its own (json.c's rules: the short escapes,
// \u00XX below 0x20, well-formed UTF-8 passed through, any other byte U+FFFD). Every top-level key of v1 is present in every object:
// fj_finish writes null (or an empty list for gates and notes) for any key a
// path did not reach, so a refusal and a full report have the same keys.
#ifndef RUNNER_FITJSON_H
#define RUNNER_FITJSON_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runner.h"

#define FIT_JSON_SCHEMA "xyntetik.runner.fit.v1"

typedef struct fj_buf { char *s; size_t n, cap; bool failed; } fj_buf;
typedef struct fj {
    fj_buf   b;
    int      depth;
    bool     more[16];
    unsigned top_seen;      // which of fj_top_keys were written at depth 1
} fj;

// v1's top-level keys after schema_version, runner_version and path
static const char *const fj_top_keys[] = {
    "model", "context", "estimate", "machine", "verdict", "plans",
    "refusal", "gates", "notes", "detail",
};

static inline void fj_put(fj_buf *b, const char *s, size_t n) {
    if (b->failed) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 1024;
        while (cap < b->n + n + 1) {
            if (cap > SIZE_MAX / 2) { b->failed = true; return; }
            cap *= 2;
        }
        char *t = realloc(b->s, cap);
        if (!t) { b->failed = true; return; }
        b->s = t;
        b->cap = cap;
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
static inline void fj_fmt(fj_buf *b, const char *fmt, ...) {
    char tmp[64];
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (k < 0 || (size_t)k >= sizeof tmp) { b->failed = true; return; }
    fj_put(b, tmp, (size_t)k);
}
// the length of a well-formed UTF-8 sequence at s[i], 0 if it is not one
static inline size_t fj_utf8(const char *s, size_t i, size_t n) {
    unsigned char c = (unsigned char)s[i];
    size_t len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (len == 0 || i + len > n) return 0;
    for (size_t k = 1; k < len; k++)
        if (((unsigned char)s[i + k] & 0xC0) != 0x80) return 0;
    unsigned char c1 = (unsigned char)s[i + 1];
    if (len == 2 && c < 0xC2) return 0;
    if (len == 3 && c == 0xE0 && c1 < 0xA0) return 0;
    if (len == 3 && c == 0xED && c1 >= 0xA0) return 0;
    if (len == 4 && c == 0xF0 && c1 < 0x90) return 0;
    if (len == 4 && (c > 0xF4 || (c == 0xF4 && c1 >= 0x90))) return 0;
    return len;
}
// s as a quoted JSON string; NULL as null
static inline void fj_quote(fj_buf *b, const char *s) {
    if (!s) { fj_put(b, "null", 4); return; }
    fj_put(b, "\"", 1);
    const size_t n = strlen(s);
    for (size_t i = 0; i < n; ) {
        const unsigned char c = (unsigned char)s[i];
        const char *esc = c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c == '\r' ? "\\r"
                        : c == '\t' ? "\\t" : c == '\b' ? "\\b" : c == '\f' ? "\\f" : NULL;
        if (esc) { fj_put(b, esc, 2); i++; continue; }
        if (c < 0x20) { fj_fmt(b, "\\u%04x", c); i++; continue; }
        if (c < 0x80) { fj_put(b, s + i, 1); i++; continue; }
        size_t len = fj_utf8(s, i, n);
        if (len == 0) { fj_put(b, "\xEF\xBF\xBD", 3); i++; continue; }   // U+FFFD
        fj_put(b, s + i, len);
        i += len;
    }
    fj_put(b, "\"", 1);
}

// a byte loop: strcmp, inlined against the constant keys, trips GCC's
// -Wstring-compare under -Werror
static inline bool fj_same(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}
static inline void fj_sep(fj *w, const char *key) {
    if (w->more[w->depth]) fj_put(&w->b, ",", 1);
    w->more[w->depth] = true;
    if (!key) return;
    if (w->depth == 1)
        for (unsigned i = 0; i < sizeof fj_top_keys / sizeof *fj_top_keys; i++)
            if (fj_same(key, fj_top_keys[i])) w->top_seen |= 1u << i;
    fj_quote(&w->b, key);
    fj_put(&w->b, ":", 1);
}
static inline void fj_open(fj *w, const char *key, char c) {
    fj_sep(w, key);
    fj_put(&w->b, &c, 1);
    if (w->depth + 1 < (int)(sizeof w->more / sizeof *w->more)) w->depth++;
    else w->b.failed = true;
    w->more[w->depth] = false;
}
static inline void fj_close(fj *w, char c) {
    if (w->depth > 0) w->depth--;
    fj_put(&w->b, &c, 1);
}
static inline void fj_obj(fj *w, const char *key) { fj_open(w, key, '{'); }
static inline void fj_arr(fj *w, const char *key) { fj_open(w, key, '['); }
static inline void fj_end(fj *w) { fj_close(w, '}'); }
static inline void fj_end_arr(fj *w) { fj_close(w, ']'); }
// a NULL value is written as null
static inline void fj_str(fj *w, const char *key, const char *v) { fj_sep(w, key); fj_quote(&w->b, v); }
static inline void fj_null(fj *w, const char *key) { fj_sep(w, key); fj_put(&w->b, "null", 4); }
static inline void fj_bool(fj *w, const char *key, bool v) {
    fj_sep(w, key);
    fj_put(&w->b, v ? "true" : "false", v ? 4 : 5);
}
static inline void fj_u64(fj *w, const char *key, uint64_t v) {
    fj_sep(w, key);
    fj_fmt(&w->b, "%llu", (unsigned long long)v);
}
static inline void fj_i64(fj *w, const char *key, int64_t v) {
    fj_sep(w, key);
    fj_fmt(&w->b, "%lld", (long long)v);
}
// v when known, else null
static inline void fj_u64_or_null(fj *w, const char *key, bool known, uint64_t v) {
    if (known) fj_u64(w, key, v); else fj_null(w, key);
}
static inline void fj_i64_or_null(fj *w, const char *key, bool known, int64_t v) {
    if (known) fj_i64(w, key, v); else fj_null(w, key);
}
// signed spare bytes: budget less need, negative for a shortfall
static inline int64_t fj_spare(uint64_t budget, uint64_t need) {
    return budget >= need ? (int64_t)(budget - need) : -(int64_t)(need - budget);
}

// the object's opening: the schema, this build's version and the path as the
// caller gave it (never resolved, so no host or user name is added)
static inline void fj_begin(fj *w, const char *path) {
    memset(w, 0, sizeof *w);
    fj_obj(w, NULL);
    fj_str(w, "schema_version", FIT_JSON_SCHEMA);
    fj_str(w, "runner_version", RUNNER_VERSION);
    fj_str(w, "path", path);
}
// a refusal: the verdict will_not_load (or unknown, for an input not given)
// and the refusal object; part and part_count 0 are written as null
static inline void fj_refusal(fj *w, const char *verdict, const char *code, const char *message,
                              uint32_t part, uint32_t part_count) {
    fj_obj(w, "verdict");
    fj_str(w, "code", verdict);
    fj_null(w, "plan");
    fj_null(w, "kv_format");
    fj_null(w, "spare_bytes");
    fj_end(w);
    fj_obj(w, "refusal");
    fj_str(w, "code", code);
    fj_str(w, "message", message);
    fj_u64_or_null(w, "part", part > 0, part);
    fj_u64_or_null(w, "part_count", part_count > 0, part_count);
    fj_end(w);
}
// one note: a closed code and the text report's own words
static inline void fj_note(fj *w, const char *code, const char *message) {
    fj_obj(w, NULL);
    fj_str(w, "code", code);
    fj_str(w, "message", message);
    fj_end(w);
}
// closes the object, with null (or []) for every top-level key not written
static inline void fj_finish(fj *w) {
    while (w->depth > 1) fj_end(w);
    for (unsigned i = 0; i < sizeof fj_top_keys / sizeof *fj_top_keys; i++) {
        if (w->top_seen & (1u << i)) continue;
        if (fj_same(fj_top_keys[i], "gates") || fj_same(fj_top_keys[i], "notes")) {
            fj_arr(w, fj_top_keys[i]);
            fj_end_arr(w);
        } else {
            fj_null(w, fj_top_keys[i]);
        }
    }
    fj_end(w);
}
// writes the object and a newline to stdout; false, with nothing written, if
// building it failed
static inline bool fj_emit(fj *w) {
    bool ok = w->b.s && !w->b.failed;
    if (ok) {
        fwrite(w->b.s, 1, w->b.n, stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }
    free(w->b.s);
    w->b = (fj_buf){0};
    return ok;
}

#endif
