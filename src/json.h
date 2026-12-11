// Minimal JSON tree parser + string escaping (for the HTTP API).
#ifndef RUNNER_JSON_H
#define RUNNER_JSON_H

#include <stddef.h>
#include <stdbool.h>

#include "compat.h"   // RUNNER_PRINTF
#include "fpclass.h"  // json_numg's finiteness test, under fast math
#include <stdio.h>

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jv jv;
struct jv {
    jtype  type;
    double num;
    // J_NUM from json_parse: the literal had no fraction and no exponent, so
    // Python's json.loads reads it as an int, not a float. `1250` and
    // `1250.0` are one double and two spellings, and a reference that
    // re-serializes its input with json.dumps (Clef's encoder) writes them
    // back differently. num_text keeps the literal itself when it has more
    // digits than a double carries exactly (sixteen or more), so a large
    // integer is written back digit for digit; otherwise it is NULL.
    bool   num_int;
    char  *num_text;
    bool   b;
    char  *str;      // J_STR (decoded, NUL-terminated)
    jv   **items;    // J_ARR / J_OBJ values
    char **keys;     // J_OBJ keys
    int    n;
};

jv         *json_parse(const char *s, size_t n); // NULL on error
// json_parse that tells why it returned NULL: *oom is true when an allocation
// failed while parsing (the text may be valid JSON), false when the text is not
// one JSON value (R2.21). A caller that treats "not JSON" as recoverable reads
// *oom as a failure instead.
jv         *json_parse_ex(const char *s, size_t n, bool *oom);
void        jv_free(jv *v);
jv         *jv_get(jv *obj, const char *key);    // NULL if absent / not object
// Replace the member `key` of obj with val (freeing the old value) or append
// it; obj takes ownership of val on success. False on a non-object or OOM
// (val is then still the caller's).
bool        jv_set(jv *obj, const char *key, jv *val);
const char *jv_str (jv *v, const char *dflt);
double      jv_num (jv *v, double dflt);
bool        jv_bool(jv *v, bool dflt);
// jv_str's problem, for fields where a wrong type must be an error: it cannot
// tell "absent" from "present but not a string", so both fall to the default
// and a caller that sent `"type": 42` is answered as if it had sent nothing.
// True when the member is absent, null, or a string (i.e. usable); false when
// it is present with some other type. Read the value with jv_str as before.
bool        jv_str_ok(jv *v);
// Range-checked JSON number readers (R6.161.18): jv_num() returns a raw double
// and falls back on missing or non-numeric fields, so casting jv_num() to int
// or float on untrusted JSON is undefined behaviour when the number lies
// outside the target type's representable range.
//
// jv_int_range: true iff v is a finite J_NUM whole number in [lo, hi] (checked
// in double before converting to int, immune to -ffast-math via fp_finite_f64).
// jv_int: the full [INT_MIN, INT_MAX] range.
// jv_float_range: true iff v is a finite J_NUM that rounds to a finite binary32
// (|d| < 2^128 - 2^103, so "%.9g"-formatted FLT_MAX round-trips to FLT_MAX) and
// lies in [lo, hi] after clamping that half-ULP binary32 tail to [-FLT_MAX, FLT_MAX].
// jv_float: the full [-FLT_MAX, FLT_MAX] finite float range.
bool        jv_int_range  (const jv *v, int lo, int hi, int *out);
bool        jv_int        (const jv *v, int *out);
bool        jv_float_range(const jv *v, double lo, double hi, float *out);
bool        jv_float      (const jv *v, float *out);

// escape s (n bytes) as JSON string content (no surrounding quotes);
// returns bytes written, always NUL-terminates within cap
size_t json_escape(const char *s, size_t n, char *out, size_t cap);

// Inverse of one escape sequence, for callers decoding a JSON string as it
// arrives rather than from a complete document. `s` points at the backslash
// and `n` is how many bytes are readable from there. Decoded UTF-8 goes to
// `out` (at most 4 bytes) with its length in *outn. Returns the input bytes
// consumed, 0 when the sequence is incomplete and more input would settle it,
// or -1 when it can never be valid.
int json_unescape(const char *s, size_t n, char out[4], int *outn);
// The single definition of "a number spelling this program reads back",
// shared with the constrained-output validators so the two can never
// disagree: a validator that completes a spelling this parser refuses lets
// a constrained model emit a document the runner cannot read. `s` is the
// NUL-terminated spelling; on acceptance the value lands in *out when out
// is non-NULL.
bool json_number_text_ok(const char *s, double *out);

// A JSON number as text: an integral value inside long long's range as an
// integer, anything else as the SHORTEST %g spelling that reads back to the
// same double -- what Python's json.dumps (repr) writes, and so what a
// reference template's `tojson` renders. `out` needs 32 bytes.
void json_format_number(double d, char out[32]);

// Growable string builder for assembling JSON/HTTP bodies.
//
// `failed` latches on allocation failure and every sb_* call then becomes a
// no-op, so a caller can build a whole body and check once at the end. A
// caller that ignores it would emit a short body that still looks successful,
// which is worse than an error: check it and answer 500. Zero-initialised
// (`sbuf b = {0}`) means healthy.
typedef struct sbuf { char *s; size_t n, cap; bool failed; } sbuf;
void sb_put(sbuf *b, const char *s, size_t n);
#define sb_lit(b, lit) sb_put(b, lit, strlen(lit))
#if defined(__GNUC__) || defined(__clang__)
void sb_fmt(sbuf *b, const char *fmt, ...) RUNNER_PRINTF(2, 3);
#else
void sb_fmt(sbuf *b, const char *fmt, ...);
#endif
void sb_esc(sbuf *b, const char *s, size_t n); // appends as JSON string content
// A number the model computed, in a JSON response: nine significant digits
// (every float32 reads back exactly), or `null` when it is not finite. JSON
// has no NaN and no infinity, and printf writes them as nan and inf, which no
// parser takes: one overflowed activation made a whole response unreadable.
void sb_num9(sbuf *b, double v);
void sb_fix6(sbuf *b, double v);   // the same rule, six decimals (a probability)
// The same rule for a line that is not an sbuf (a FILE, a printf): v with
// `digits` significant digits in out, or "null"; returns out, for a %s.
// Inline, so a caller that links no json.o (model.c's traces in the test
// binaries) needs only this header.
static inline const char *json_numg(char out[32], int digits, double v) {
    if (fp_finite_f64(v)) snprintf(out, 32, "%.*g", digits, v);
    else snprintf(out, 32, "null");
    return out;
}
// A double at full precision (json_format_number: the shortest spelling that
// reads back exactly), or null when it is not finite: a measurement that is
// a double all the way, as derive's reports are.
void sb_numj(sbuf *b, double v);
void sb_str(sbuf *b, const char *s);           // appends s as a quoted JSON string; NULL as null

// re-serialize a parsed value (inverse of json_parse, minus formatting).
// Compact -- no space after ':' or ',' -- and that is the HTTP API's format:
// every response body the server emits comes out of here.
void jv_dump(const jv *v, sbuf *o);

// The same JSON with jinja's `tojson` spacing: ", " between members and ": "
// after a key. NOT a prettier jv_dump -- it exists because several families
// declare their tools through `{{ tool | tojson }}` (chatml.jinja:11,
// chatml-think.jinja:9, ornith.jinja:50, muse.jinja:73) and that block is
// prompt text the model was trained on verbatim, so the separators are part
// of the contract. Use it ONLY when reproducing a reference template that
// pipes the value through `tojson`; the API response path stays on jv_dump,
// where these bytes would be gratuitous drift in every body.
//
// Known residual, NOT fixed here: `jv` stores every number as a double, so
// this cannot reproduce python's int/float distinction (`1.0` comes back as
// `1`) and formats non-integral values with "%.10g" rather than python's
// shortest round-trip repr. Schema numerals in practice (0, 100, 0.01) agree;
// a float needing more than 10 significant digits, a non-integral value
// written as `1.0`, or an integer past 2^63 will not.
void jv_dump_tojson(const jv *v, sbuf *o);

// jinja's `| dictsort` over an object's members: fills `order` (which must
// hold v->n ints) with member indices sorted by key.
//
// It lives here, next to jv, because TWO unrelated modules need the identical
// order and must not each guess it: template.c renders gemma4's declarations
// and call blocks with dictsorted keys, and schema_tools.c compiles the
// grammar that constrains those same blocks. A disagreement between the two
// would be a grammar that rejects the model's own trained output.
//
// jinja's default is case_sensitive=False and python's sort is stable, so the
// order is by LOWERCASED key with ties left in insertion order.
void jv_dictsort(const jv *obj, int *order);

// The deepest container nesting this project's JSON goes to, stated ONCE
// because two modules enforce it and they disagreed. json_parse refuses past
// it; jsonmode's streaming validator sizes its container stack to it and so
// cannot accept a document the parser would then refuse.
//
// They used to be 128 and 200, and the gap was reachable: a document nested
// between 129 and 200 levels was accepted by the validator, closed by
// sval_close, and then rejected by json_parse -- which is precisely the
// closer's published guarantee ("what went on the wire parses") failing. The
// fuzzer found it on 2026-09-07 (tests/fuzz/corpus/sval_trial/seed-deep-nesting).
// Refusing early is the fail-closed direction: the engine never emits a
// document it cannot itself read.
//
// The two counts are not the same count, which is the part that makes a
// single number wrong: json_parse charges a level to EVERY value, containers
// and scalars alike, so the scalar inside N nested containers is parsed at
// depth N+1. The validator's stack holds containers only. Sizing it to the
// parser's bound therefore still admits one document the parser refuses --
// the one whose innermost container holds a scalar -- which is exactly the
// case the fuzzer produced (123 arrays around a `true`).
#define JSON_MAX_DEPTH 128                            // parser: any value
#define JSON_MAX_CONTAINER_DEPTH (JSON_MAX_DEPTH - 1) // validator: containers

#endif
