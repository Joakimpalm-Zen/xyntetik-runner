// Tokenizers: SentencePiece-style (llama) and byte-level BPE (gpt2).
#include <math.h>
#include "tokenizer.h"
#include "arch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <limits.h>

enum { TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER_DEFINED = 4,
       TT_UNUSED = 5, TT_BYTE = 6 };

// Set by an encode helper when it drops a text segment because a temporary
// allocation failed; each public encode clears it on entry and returns -1 when
// it is set, so an OOM is never mistaken for a legitimately shorter prompt.
// Per THREAD, not per tokenizer: parallel server slots share one tokenizer
// and encode on their own threads, and the flag used to live in the shared
// struct, where one slot's clear could erase another's OOM (a race TSan
// reported under four concurrent requests; tests/test_tokenizer_race.c).
// An encode runs start to finish on the calling thread, so a thread-local
// flag is exactly per call.
static _Thread_local bool tls_encode_oom;

// ---------------------------------------------------------------- hashmap

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 0x100000001b3ull; }
    return h;
}

// Publishing the capacity before the table exists would leave hmap_put masking
// an index into a NULL `e`, so cap is set only once the allocation succeeded.
// hmap_get already treats a NULL table as empty.
static bool hmap_init(hmap *m, size_t expect) {
    size_t cap = 16;
    while (cap < expect * 2 && cap <= SIZE_MAX / 2) cap <<= 1;
    hmap_ent *e = calloc(cap, sizeof(hmap_ent));
    if (!e) { m->e = NULL; m->cap = 0; return false; }
    m->e = e;
    m->cap = cap;
    return true;
}

static void hmap_put(hmap *m, const char *k, size_t klen, int v) {
    size_t i = fnv1a(k, klen) & (m->cap - 1);
    while (m->e[i].key) {
        if (m->e[i].klen == klen && memcmp(m->e[i].key, k, klen) == 0) {
            return; // keep first entry (matches gguf duplicate handling)
        }
        i = (i + 1) & (m->cap - 1);
    }
    m->e[i] = (hmap_ent){ k, (uint32_t)klen, v };
}

static int hmap_get(const hmap *m, const char *k, size_t klen) {
    if (!m->e) return -1;
    size_t i = fnv1a(k, klen) & (m->cap - 1);
    while (m->e[i].key) {
        if (m->e[i].klen == klen && memcmp(m->e[i].key, k, klen) == 0)
            return m->e[i].val;
        i = (i + 1) & (m->cap - 1);
    }
    return -1;
}

// ---------------------------------------------------------------- utf8

static int u8_len(uint8_t c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static uint32_t u8_decode(const char *s, int len) {
    const uint8_t *p = (const uint8_t *)s;
    switch (len) {
        case 2: return ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
        case 3: return ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        case 4: return ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) |
                       ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        default: return p[0];
    }
}

static int u8_encode(uint32_t cp, char *out) {
    if (cp < 0x80)  { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

// ---------------------------------------------------------------- nfc
//
// Unicode normalization form C, for the tokenizers whose publisher declares
// it ({"type": "NFC"} in Qwen's tokenizer.json, Qwen2 through Qwen3.8). The
// reference tokenizer normalizes every run of text between special tokens
// before it splits it, so "cafe" + U+0301 is the one token " café" there and
// was two tokens here until 2026-10-16 (found by the Clef gold run). The
// algorithm is UAX #15's: full canonical decomposition, canonical ordering,
// canonical composition; the tables are generated (scripts/gen-unicode-nfc.py).

#include "unicode_nfc.h"
#include "unicode_classes.h"

static uint32_t nfc_class(uint32_t cp) {
    size_t lo = 0, hi = sizeof nfc_ccc / sizeof *nfc_ccc;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < nfc_ccc[mid][0]) hi = mid;
        else if (cp > nfc_ccc[mid][1]) lo = mid + 1;
        else return nfc_ccc[mid][2];
    }
    return 0;
}

enum { NFC_SBASE = 0xAC00, NFC_LBASE = 0x1100, NFC_VBASE = 0x1161, NFC_TBASE = 0x11A7,
       NFC_LCOUNT = 19, NFC_VCOUNT = 21, NFC_TCOUNT = 28,
       NFC_NCOUNT = NFC_VCOUNT * NFC_TCOUNT, NFC_SCOUNT = NFC_LCOUNT * NFC_NCOUNT };

// the full canonical decomposition of cp into out (at most 4 code points)
static int nfc_decompose(uint32_t cp, uint32_t *out) {
    if (cp >= NFC_SBASE && cp < NFC_SBASE + NFC_SCOUNT) {
        uint32_t si = cp - NFC_SBASE;
        out[0] = NFC_LBASE + si / NFC_NCOUNT;
        out[1] = NFC_VBASE + (si % NFC_NCOUNT) / NFC_TCOUNT;
        uint32_t t = si % NFC_TCOUNT;
        if (t) { out[2] = NFC_TBASE + t; return 3; }
        return 2;
    }
    size_t lo = 0, hi = sizeof nfc_dec / sizeof *nfc_dec;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < nfc_dec[mid][0]) hi = mid;
        else if (cp > nfc_dec[mid][0]) lo = mid + 1;
        else {
            uint32_t n = nfc_dec[mid][2];
            for (uint32_t i = 0; i < n; i++) out[i] = nfc_dec_pool[nfc_dec[mid][1] + i];
            return (int)n;
        }
    }
    out[0] = cp;
    return 1;
}

// the primary composite of (a, b), or 0
static uint32_t nfc_compose(uint32_t a, uint32_t b) {
    if (a >= NFC_LBASE && a < NFC_LBASE + NFC_LCOUNT &&
        b >= NFC_VBASE && b < NFC_VBASE + NFC_VCOUNT)
        return NFC_SBASE + ((a - NFC_LBASE) * NFC_VCOUNT + (b - NFC_VBASE)) * NFC_TCOUNT;
    if (a >= NFC_SBASE && a < NFC_SBASE + NFC_SCOUNT && (a - NFC_SBASE) % NFC_TCOUNT == 0 &&
        b > NFC_TBASE && b < NFC_TBASE + NFC_TCOUNT)
        return a + (b - NFC_TBASE);
    size_t lo = 0, hi = sizeof nfc_comp / sizeof *nfc_comp;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        uint32_t ma = nfc_comp[mid][0], mb = nfc_comp[mid][1];
        if (a < ma || (a == ma && b < mb)) hi = mid;
        else if (a > ma || (a == ma && b > mb)) lo = mid + 1;
        else return nfc_comp[mid][2];
    }
    return 0;
}

// strict UTF-8 decode of s[0..n) into cp; false on any malformed sequence
static bool nfc_utf8_decode(const char *s, size_t n, uint32_t *cp, size_t *ncp) {
    size_t k = 0;
    for (size_t i = 0; i < n; ) {
        uint8_t c = (uint8_t)s[i];
        int l = u8_len(c);
        if ((l == 1 && c >= 0x80) || i + (size_t)l > n) return false;
        for (int j = 1; j < l; j++)
            if (((uint8_t)s[i + j] & 0xC0) != 0x80) return false;
        uint32_t v = u8_decode(s + i, l);
        if ((l == 2 && v < 0x80) || (l == 3 && v < 0x800) || (l == 4 && v < 0x10000) ||
            v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF))
            return false;
        cp[k++] = v;
        i += (size_t)l;
    }
    *ncp = k;
    return true;
}

// NFC of s[0..n) as a malloc'd string in *out (length *out_n), or false when
// the text needs no change: nothing at or above U+0300, or not valid UTF-8
// (which the reference could not have been given, so it is left as bytes).
// *oom is set when an allocation failed.
static bool nfc_utf8(const char *s, size_t n, char **out, size_t *out_n, bool *oom) {
    *out = NULL;
    bool any = false;
    for (size_t i = 0; i < n; i++)
        if ((uint8_t)s[i] >= 0xCC) { any = true; break; }   // lead byte of U+0300+
    if (!any || n > SIZE_MAX / (4 * sizeof(uint32_t)) - 1) return false;
    uint32_t *cp = malloc(sizeof(uint32_t) * (n + 1));
    uint32_t *d = malloc(sizeof(uint32_t) * (4 * n + 1));
    if (!cp || !d) { free(cp); free(d); *oom = true; return false; }
    size_t ncp = 0;
    if (!nfc_utf8_decode(s, n, cp, &ncp)) { free(cp); free(d); return false; }
    size_t nd = 0;
    for (size_t i = 0; i < ncp; i++) nd += (size_t)nfc_decompose(cp[i], d + nd);
    free(cp);
    // canonical ordering: a stable sort of each run of non-starters by class
    // (every class is 1..240, so one byte holds it, looked up once). A run is
    // a handful of marks in real text, and a short one sorts by insertion. A
    // long one sorts by counting: the insertion sort that stood here alone
    // was O(r^2) in the run, and a request can be one run of marks out of
    // class order (2026-10-16: 128 KB took 8.4 s before inference began).
    // Both sorts are stable, so marks of one class keep their order.
    uint8_t *cls = malloc(nd + 1);
    uint32_t *tmp = NULL;   // the counting sort's scratch, on the first long run
    if (!cls) { free(d); *oom = true; return false; }
    for (size_t i = 0; i < nd; i++) cls[i] = (uint8_t)nfc_class(d[i]);
    for (size_t a = 0, b; a < nd; a = b) {
        if (!cls[a]) { b = a + 1; continue; }
        for (b = a + 1; b < nd && cls[b]; b++) {}
        if (b - a <= 32) {
            for (size_t i = a + 1; i < b; i++) {
                uint32_t c = d[i];
                uint8_t k = cls[i];
                size_t j = i;
                for (; j > a && cls[j - 1] > k; j--) { d[j] = d[j - 1]; cls[j] = cls[j - 1]; }
                d[j] = c;
                cls[j] = k;
            }
            continue;
        }
        if (!tmp && !(tmp = malloc(sizeof(uint32_t) * nd))) {
            free(cls); free(d); *oom = true; return false;
        }
        size_t count[256] = { 0 }, at[256];
        for (size_t i = a; i < b; i++) count[cls[i]]++;
        for (size_t k = 0, pos = a; k < 256; k++) { at[k] = pos; pos += count[k]; }
        for (size_t i = a; i < b; i++) tmp[at[cls[i]]++] = d[i];
        memcpy(d + a, tmp + a, sizeof(uint32_t) * (b - a));
        for (size_t k = 1, pos = a; k < 256; k++) {
            memset(cls + pos, (int)k, count[k]);
            pos += count[k];
        }
    }
    free(tmp);
    // canonical composition (UAX #15, the sample algorithm); it writes d only
    // at or before the index it reads, so cls[i] is still d[i]'s class
    size_t w = 0;
    if (nd > 0) {
        size_t starter = 0;
        uint32_t last = cls[0] ? 256 : 0;
        w = 1;
        for (size_t i = 1; i < nd; i++) {
            uint32_t c = d[i], k = cls[i];
            uint32_t comp = (last == 256) ? 0 : nfc_compose(d[starter], c);
            if (comp && (last < k || last == 0)) {
                d[starter] = comp;
            } else {
                if (k == 0) starter = w;
                last = k;
                d[w++] = c;
            }
        }
    }
    free(cls);
    char *o = malloc(4 * w + 1);
    if (!o) { free(d); *oom = true; return false; }
    size_t on = 0;
    for (size_t i = 0; i < w; i++) on += (size_t)u8_encode(d[i], o + on);
    o[on] = 0;
    free(d);
    *out = o;
    *out_n = on;
    return true;
}

// ---------------------------------------------------------------- init

// Length descending, then id ascending. The id tiebreak is what lets plain
// qsort stand in for the stable insertion sort this replaced: the list is
// built in ascending id order, so a stable sort leaves equal-length runs in id
// order and this comparator reproduces that exactly. It also makes the
// ordering a TOTAL order, which qsort requires and a bare length compare is
// not.
typedef struct { uint64_t n; int id; } special_key;

static int cmp_special_key(const void *a, const void *b) {
    const special_key *x = a, *y = b;
    if (x->n != y->n) return x->n < y->n ? 1 : -1;
    return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
}

// qsort_r is not portable, so the ordering key is materialised rather than
// passed as context.
//
// This was an insertion sort, on the reading that "special token lists are
// tiny". That is the FILE's choice, not an invariant: n_special is built from
// tokenizer.ggml.token_type, one entry per vocabulary token, with no cap. A
// GGUF whose specials fall into two large equal-length runs in ascending order
// is the worst case for any quadratic sort, and the cost is exactly n^2 --
// measured on a generated fixture: 1.2 s at 100k specials, 4.8 s at 200k,
// 11.4 s at 300k, minutes at the vocabulary sizes a real download can carry.
// In --serve that time is spent inside a swap, so one request naming a hostile
// model parks the slot for the whole of it.
static bool sort_specials(tokenizer *t) {
    if (t->n_special <= 1) return true;
    special_key *keys = malloc(sizeof(*keys) * (size_t)t->n_special);
    if (!keys) return false;
    for (int i = 0; i < t->n_special; i++)
        keys[i] = (special_key){ t->tokens[t->special_ids[i]].n,
                                 t->special_ids[i] };
    qsort(keys, (size_t)t->n_special, sizeof(*keys), cmp_special_key);
    for (int i = 0; i < t->n_special; i++) t->special_ids[i] = keys[i].id;
    free(keys);
    return true;
}

// Regroup the sorted special list by first byte, in place of an n_vocab-sized
// array that tok_encode had to walk end to end at EVERY input byte. A match
// requires all of a token's bytes to be equal, so a candidate whose first byte
// differs could never have matched: the grouping removes work, not candidates,
// and a counting sort keeps each group in the length-descending order that
// decides which of several matches wins.
static bool bucket_specials(tokenizer *t) {
    int *out = malloc(sizeof(int) * (size_t)(t->n_special > 0 ? t->n_special : 1));
    if (!out) return false;
    int pos[256];
    memset(t->sb_off, 0, sizeof(t->sb_off));
    for (int i = 0; i < t->n_special; i++)
        t->sb_off[(uint8_t)t->tokens[t->special_ids[i]].s[0] + 1]++;
    for (int b = 0; b < 256; b++) {
        t->sb_off[b + 1] += t->sb_off[b];
        pos[b] = t->sb_off[b];
    }
    for (int i = 0; i < t->n_special; i++)
        out[pos[(uint8_t)t->tokens[t->special_ids[i]].s[0]]++] = t->special_ids[i];
    free(t->special_ids);
    t->special_ids = out;
    return true;
}

// All-zero scores carry no ordering, so the merge loop in spm_encode would
// just take the leftmost candidate every round.
static bool spm_scores_degenerate(const tokenizer *t) {
    if (!t->scores) return true;
    for (int i = 0; i < t->n_vocab; i++)
        if (t->scores[i] != 0.0f) return false;
    return true;
}

// Rebuild scores from merge rank, highest score first, so spm_encode picks
// merges in BPE order. A piece that is no merge's result gets -inf: BPE only
// ever produces multi-character pieces through a merge, so anything absent
// here must never be merged into. Requires t->vocab to be populated.
//
// Returns false only when an allocation failed. A model that simply carries no
// merges is left exactly as it was and still reports success — that is not an
// error, and the caller must not abort the load over it.
static bool spm_scores_from_merges(tokenizer *t, gguf_file *g) {
    gguf_kv *mg = gguf_get(g, "tokenizer.ggml.merges");
    if (!mg || mg->type != GGUF_T_ARR || mg->arr_type != GGUF_T_STR || mg->arr_n == 0)
        return true;

    if (!t->scores) {
        t->scores = malloc(sizeof(float) * (size_t)t->n_vocab);
        if (!t->scores) return false;
    }
    for (int i = 0; i < t->n_vocab; i++) t->scores[i] = -FLT_MAX;

    char stack[512];
    for (uint64_t r = 0; r < mg->arr_n; r++) {
        const char *m = mg->arr_str[r].s;
        size_t n = mg->arr_str[r].n;
        // "left right": split on the first space, the pieces themselves use
        // U+2581 rather than a literal space. A merge too long for the stack
        // buffer is joined on the heap rather than left without a score.
        const char *sep = memchr(m, ' ', n);
        if (!sep) continue;
        char *buf = n - 1 <= sizeof stack ? stack : malloc(n - 1);
        if (!buf) return false;
        size_t left = (size_t)(sep - m);
        memcpy(buf, m, left);
        memcpy(buf + left, sep + 1, n - left - 1);
        int id = hmap_get(&t->vocab, buf, n - 1);
        if (buf != stack) free(buf);
        if (id >= 0) t->scores[id] = -(float)r;
    }
    return true;
}

// bos/eos/unk are not labels: they are indices the engine writes through. bos
// is emitted into the token stream, the stream seeds the sampler's penalty
// window, and the penalty is `logits[tok] /= repeat_penalty` — a
// read-modify-write at whatever index the file named. 0xFFFFFFFF is the
// conventional "this model has none" and stays legal; anything else outside
// [0, n_vocab) is a broken file, and a broken file fails closed at load.
static bool special_id_ok(const tokenizer *t, const char *key, int id) {
    if (id == -1 || (id >= 0 && id < t->n_vocab)) return true;
    fprintf(stderr, "error: %s is %d, outside the %d-token vocabulary\n",
            key, id, t->n_vocab);
    return false;
}

static bool gguf_str_arr_has(gguf_file *g, const char *key, const char *want) {
    gguf_kv *kv = gguf_get(g, key);
    if (!kv || kv->type != GGUF_T_ARR || kv->arr_type != GGUF_T_STR) return false;
    for (uint64_t i = 0; i < kv->arr_n; i++)
        if (kv->arr_str[i].s && strcmp(kv->arr_str[i].s, want) == 0) return true;
    return false;
}

// A file labelled qwen35 whose model was trained with the qwen2 split: the
// rule that knows it and the header fields it matched, or NULL. The label
// cannot say so. llama.cpp's converter hashes the tokenizer's reading of a
// fixed text (conversion/base.py, get_vocab_base_pre); the two splits hash
// apart, since the text carries Khmer vowel signs, but both hashes are
// registered as "qwen35" (d30d75d9 for Qwen's own tokenizer.json, 1444df51 for
// the \p{L}+ one), so no published label carries the difference. transformers
// 5.x reads every Qwen3.5/3.6 tokenizer.json with the qwen2 regex, in memory
// and on save, so a finetune trained under it saw the qwen2 split and ships a
// tokenizer.json that says so (R4.27.5). A file labelled "qwen2", the honest
// label for that split, gets it from the name; a file already published as
// qwen35 is told by what its converter wrote into the header.
static const char *qwen2_trained_rule(gguf_file *g) {
    const char *arch = gguf_get_str(g, "general.architecture", "");
    const arch_id id = arch_find(arch)->id;
    const char *name = gguf_get_str(g, "general.name", "");
    // Clef (Cloudflare's Qwen3.8 and Qwen3.5 post-trains) was trained with
    // the qwen2 split: its tokenizer.json carries \p{L}+ where Qwen's own
    // carries [\p{L}\p{M}]+, and transformers builds the qwen2 regex for it
    // (the publisher's encode_record splits "हिन्..." at
    // every mark). llama.cpp's converter still writes "qwen35" into every
    // Clef GGUF, so the declared name is read as the trained-with split here;
    // text with combining marks tokenizes differently from llama.cpp by design.
    if (id == ARCH_CLEF)
        return "Clef (general.architecture clef)";
    // XiaomiMiMo's Qwen3.5 distill (MiMo-V2.6-Distill-Qwen-9B) is the same
    // case on an ordinary qwen35 file: its tokenizer.json at 1f09ddcc carries
    // the qwen2 regex (\p{L}+, marks never join a letter run) over Qwen3.5's
    // vocabulary, and the converter wrote "qwen35". Its architecture names
    // nothing, so the file is told by its own chat template: the compact
    // `<tool_call><function=` opener only MiMo's writes (template.c,
    // TMPL_MIMO). Measured on the bartowski Q4_K_M: 3 of 721 corpus strings,
    // all Devanagari or Thai, differed under the qwen35 split, 0 under qwen2.
    if (strstr(gguf_get_str(g, "tokenizer.chat_template", ""), "<tool_call><function="))
        return "XiaomiMiMo's Qwen3.5 distill (the chat template's <tool_call><function= opener)";
    // openbmb's MiniCPM-V-4.7-35B-A3B: tokenizer.json at 98e79ba9 carries the
    // qwen2 regex over Qwen3.6's vocabulary (its config was saved by
    // transformers 5.18.0). Every GGUF of openbmb/MiniCPM-V-4.7-35B-A3B-gguf
    // at cf943fbe, the thinking ones too, names the checkpoint
    // "35a3_hf_v47_0923". Under qwen35, 3 of 721 corpus strings and 5,503
    // vocabulary entries differed from the publisher's tokenizer (R4.27.2).
    if (id == ARCH_QWEN35MOE && strcmp(name, "35a3_hf_v47_0923") == 0)
        return "openbmb's MiniCPM-V-4.7-35B-A3B (general.name 35a3_hf_v47_0923)";
    // empero-ai's Qwen3.8-35B-A3B-Distill, a finetune of Qwen3.6-35B-A3B:
    // tokenizer.json at bcc2dbe2 is exactly what transformers 5.x writes on
    // re-saving Qwen3.6's (its config: 5.17.0). The GGUFs of
    // empero-ai/Qwen3.8-35B-A3B-Distill-GGUF at b1f9d1dc name the model
    // "Ours", tag it empero-ai, and name Qwen3.6-35B-A3B as the base. Under
    // qwen35, 3 of 721 and 5,503 differed, as for MiniCPM-V (R4.27.1).
    if (id == ARCH_QWEN35MOE && strcmp(name, "Ours") == 0 &&
        gguf_str_arr_has(g, "general.tags", "empero-ai") &&
        strcmp(gguf_get_str(g, "general.base_model.0.repo_url", ""),
               "https://huggingface.co/Qwen/Qwen3.6-35B-A3B") == 0)
        return "empero-ai's Qwen3.8-35B-A3B-Distill (general.name Ours, general.tags "
               "empero-ai, general.base_model.0.repo_url Qwen/Qwen3.6-35B-A3B)";
    // The project's own Clef backbone (Joakimpalm-Zen/Cloudflare-clef-IQ3_S-
    // recovered-GGUF, Clef-backbone-IQ3_S.gguf): Clef's backbone in Runner's
    // qwen35 view, so its architecture is not clef and the rule above misses
    // it. Its tokenizer is Cloudflare/clef's (tokenizer.json 06b95093, the
    // qwen2 split), and its recovery adapters were trained on that split's
    // ids. Under qwen35, 3 of 721 corpus strings and 5,503 vocabulary entries
    // differed from the publisher's tokenizer (R4.36).
    if (id == ARCH_QWEN35 && strcmp(name, "Clef Backbone View") == 0)
        return "the project's Clef backbone (general.name Clef Backbone View)";
    return NULL;
}

static int g_tok_repair_pin = -1;

void tok_repair_pin(int mode) {
    g_tok_repair_pin = mode;
}

static bool tok_repair_enabled(void) {
    if (g_tok_repair_pin >= 0) return g_tok_repair_pin != 0;
    const char *e = getenv("RUNNER_TOK_REPAIR");
    if (!e || !*e) return true;
    return strcmp(e, "0") != 0 && strcmp(e, "off") != 0 &&
           strcmp(e, "false") != 0 && strcmp(e, "OFF") != 0 &&
           strcmp(e, "FALSE") != 0;
}

static bool tok_is_declared_eog(const tokenizer *t, int id) {
    for (int i = 0; i < t->n_eog; i++)
        if (t->eog_ids[i] == id) return true;
    return false;
}

static void tok_repair_record(tokenizer *t, int id) {
    enum { CAP = (int)(sizeof(t->repaired_ctrl_ids) / sizeof(*t->repaired_ctrl_ids)) };
    t->n_repaired_ctrl_total++;
    int pos = t->n_repaired_ctrl;
    if (pos < CAP) {
        t->n_repaired_ctrl++;
    } else if (id >= t->repaired_ctrl_ids[CAP - 1]) {
        return;
    } else {
        pos = CAP - 1;
    }
    while (pos > 0 && t->repaired_ctrl_ids[pos - 1] > id) {
        t->repaired_ctrl_ids[pos] = t->repaired_ctrl_ids[pos - 1];
        pos--;
    }
    t->repaired_ctrl_ids[pos] = id;
}

// R4.50.13: demote BPE merge-output CONTROL tokens (excluding bos/eos/unk/eog)
// to USER_DEFINED. Added non-special words in BPE tokenizers (e.g. "Mathias"
// and "python" in LiquidAI/LFM2.5-350M-GGUF) are matched before BPE and
// rendered on decode; mistyping them CONTROL hides them in tok_decode and masks
// them in JSON/schema mode while keeping special_ids match-first encoding.
// Demoting to USER_DEFINED fixes decode and masking and preserves encode parity.
static void tok_repair_control_merges(tokenizer *t, const gguf_kv *mg) {
    if (!t->ttype || !mg || !tok_repair_enabled()) return;
    char joined[1024];
    for (uint64_t i = 0; i < mg->arr_n; i++) {
        const gg_str *ms = &mg->arr_str[i];
        const char *sp = memchr(ms->s, ' ', ms->n);
        if (!sp || sp == ms->s || sp + 1 >= ms->s + ms->n) continue;
        size_t llen = (size_t)(sp - ms->s);
        size_t rlen = ms->n - llen - 1;
        size_t jlen = llen + rlen;
        if (jlen == 0 || jlen > sizeof(joined)) continue;
        memcpy(joined, ms->s, llen);
        memcpy(joined + llen, sp + 1, rlen);
        int id = hmap_get(&t->vocab, joined, jlen);
        if (id < 0 || id >= t->n_vocab) continue;
        if (t->ttype[id] != TT_CONTROL) continue;
        if (id == t->bos_id || id == t->eos_id || id == t->unk_id ||
            tok_is_declared_eog(t, id))
            continue;
        t->ttype[id] = TT_USER_DEFINED;
        tok_repair_record(t, id);
    }
}

static size_t tok_buf_put(char *out, size_t cap, size_t pos, const char *s, size_t n) {
    if (pos + 1 >= cap) return pos;
    size_t avail = cap - 1 - pos;
    size_t take = n < avail ? n : avail;
    if (take > 0) memcpy(out + pos, s, take);
    pos += take;
    out[pos] = '\0';
    return pos;
}

static size_t tok_buf_str(char *out, size_t cap, size_t pos, const char *s) {
    return tok_buf_put(out, cap, pos, s, strlen(s));
}

void tok_format_repair_line(const tokenizer *t, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!t || t->n_repaired_ctrl_total <= 0) return;
    char num[32];
    int n = snprintf(num, sizeof(num), "%d", t->n_repaired_ctrl_total);
    size_t pos = 0;
    pos = tok_buf_str(out, cap, pos, "tokenizer: demoted ");
    if (n > 0) pos = tok_buf_put(out, cap, pos, num, (size_t)n);
    pos = tok_buf_str(out, cap, pos, " merge-output CONTROL token(s) to USER_DEFINED: ");
    for (int i = 0; i < t->n_repaired_ctrl; i++) {
        if (i > 0) pos = tok_buf_str(out, cap, pos, ", ");
        int id = t->repaired_ctrl_ids[i];
        n = snprintf(num, sizeof(num), "%d", id);
        if (n > 0) pos = tok_buf_put(out, cap, pos, num, (size_t)n);
        pos = tok_buf_str(out, cap, pos, " \"");
        if (id >= 0 && id < t->n_vocab && t->tokens[id].s) {
            const char *s = t->tokens[id].s;
            size_t sl = t->tokens[id].n;
            for (size_t k = 0; k < sl; k++) {
                unsigned char c = (unsigned char)s[k];
                if (c == '"' || c == '\\') {
                    char esc[2] = { '\\', (char)c };
                    pos = tok_buf_put(out, cap, pos, esc, 2);
                } else if (c < 0x20 || c == 0x7f) {
                    char esc[8];
                    int en = snprintf(esc, sizeof(esc), "\\x%02x", c);
                    if (en > 0) pos = tok_buf_put(out, cap, pos, esc, (size_t)en);
                } else {
                    pos = tok_buf_put(out, cap, pos, &s[k], 1);
                }
            }
        }
        pos = tok_buf_str(out, cap, pos, "\"");
    }
    if (t->n_repaired_ctrl_total > t->n_repaired_ctrl) {
        pos = tok_buf_str(out, cap, pos, ", ... (");
        n = snprintf(num, sizeof(num), "%d", t->n_repaired_ctrl_total - t->n_repaired_ctrl);
        if (n > 0) pos = tok_buf_put(out, cap, pos, num, (size_t)n);
        pos = tok_buf_str(out, cap, pos, " more)");
    }
    pos = tok_buf_str(out, cap, pos, " (RUNNER_TOK_REPAIR=0 to keep raw types)");
    (void)pos;
}

void tok_route_append(char *route_json, size_t cap, const tokenizer *t) {
    if (!route_json || cap == 0 || !t || t->n_repaired_ctrl_total <= 0) return;
    size_t len = strlen(route_json);
    if (len < 2 || route_json[len - 1] != '}') return;
    char add[512];
    size_t pos = 0;
    add[0] = '\0';
    pos = tok_buf_str(add, sizeof(add), pos, ",\"tok_repair\":[");
    for (int i = 0; i < t->n_repaired_ctrl; i++) {
        char num[32];
        int n = snprintf(num, sizeof(num), "%s%d", i ? "," : "", t->repaired_ctrl_ids[i]);
        if (n > 0) pos = tok_buf_put(add, sizeof(add), pos, num, (size_t)n);
    }
    pos = tok_buf_str(add, sizeof(add), pos, "]");
    if (t->n_repaired_ctrl_total > t->n_repaired_ctrl) {
        char num[32];
        int n = snprintf(num, sizeof(num), ",\"tok_repair_total\":%d", t->n_repaired_ctrl_total);
        if (n > 0) pos = tok_buf_put(add, sizeof(add), pos, num, (size_t)n);
    }
    if (len - 1 + pos + 2 > cap) return;
    memcpy(route_json + len - 1, add, pos);
    route_json[len - 1 + pos] = '}';
    route_json[len - 1 + pos + 1] = '\0';
}

bool tokenizer_init(tokenizer *t, gguf_file *g) {
    memset(t, 0, sizeof(*t)); t->encode_fn = tok_encode;

    const char *model = gguf_get_str(g, "tokenizer.ggml.model", "llama");
    if (strcmp(model, "llama") == 0) t->model = TOK_SPM;
    else if (strcmp(model, "gpt2") == 0) t->model = TOK_BPE;
    else if (strcmp(model, "gemma4") == 0) t->model = TOK_BPE_SPM;
    else {
        fprintf(stderr, "error: unsupported tokenizer model '%s'\n", model);
        return false;
    }

    // Split rules for the BPE families we have ground truth for. Everything
    // else, including a missing key, keeps the original GPT-2 behavior rather
    // than being retokenized by rules it was not checked against; a BPE file
    // that names a split this table lacks is told so (pre_unknown, below),
    // because GPT-2 is then a guess, not the file's rule.
    const char *pre = gguf_get_str(g, "tokenizer.ggml.pre", "");
    if (strcmp(pre, "llama-bpe") == 0)   t->pre = TOK_PRE_LLAMA3;
    else if (strcmp(pre, "dbrx") == 0)   t->pre = TOK_PRE_LLAMA3; // llama.cpp: "same as llama3" (granite 4.1 ships this)
    // Liquid LFM2 / LFM2.5: the publisher's tokenizer.json splits with the
    // Llama 3 regex; lfm2 ignores merges (below), which on the 1.2B's and
    // 350M's vocabulary changes nothing
    else if (strcmp(pre, "lfm2") == 0)   t->pre = TOK_PRE_LLAMA3;
    else if (strcmp(pre, "granite-docling") == 0) t->pre = TOK_PRE_GPT2; // llama.cpp: the plain GPT-2 regex (granite 4.2 ships this)
    // minicpm5 (openbmb/MiniCPM5-2B tokenizer.json at f9740005): a Split on
    // \p{N}{1,3} FOLLOWED BY the Llama 3 regex, applied in that order
    // (llama.cpp's MINICPM5 table carries the two expressions verbatim). The
    // digits fall into groups of three and letters absorb one leading
    // punctuation mark ("-level"), as under llama-bpe; the GPT-2 fallback
    // read 210 of the 721 corpus strings differently. The order matters
    // once: a whitespace run that ends at a digit group is a whole piece
    // before the Llama 3 regex ever sees it, so its `\s+(?!\S)` keeps the
    // run entire ("  1" is "  ", "1"), where llama-bpe's single pass splits
    // off the last space. Three of the 721 strings turn on that.
    else if (strcmp(pre, "minicpm5") == 0) t->pre = TOK_PRE_MINICPM5;
    // spark2_5 (XHToken/Spark-X2.6-4B tokenizer.json at d1b5f260, identical in
    // X2.5): \p{N}{1,3}, then CJK runs, then afmoe's main regex with its
    // newline clauses narrowed, then Digits(individual). llama.cpp's
    // SPARK2_5 table carries the same expressions (spark25_split_next).
    else if (strcmp(pre, "spark2_5") == 0) t->pre = TOK_PRE_SPARK25;
    // k2-horizon (IFM/K2-Horizon tokenizer.json): one Split,
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+
    //   | \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    // under NFC. llama.cpp's K2_HORIZON table carries the same expression.
    else if (strcmp(pre, "k2-horizon") == 0) t->pre = TOK_PRE_K2H;
    else if (strcmp(pre, "qwen2") == 0)  t->pre = TOK_PRE_QWEN2;
    // stablelm2: llama.cpp puts LLAMA_VOCAB_PRE_TYPE_STABLELM2 in the same
    // case as QWEN2, so it is the qwen2 regex, whose \p{N} matches ONE digit.
    // Without this row the file fell through to the plain GPT-2 default, which
    // puts no cap on a digit run, and 259 of 721 corpus strings tokenized
    // differently from the publisher's own tokenizer: "1234567890" came out as
    // 123/456/78/90 where the reference gives ten single digits (2026-09-07).
    else if (strcmp(pre, "stablelm2") == 0) t->pre = TOK_PRE_QWEN2;
    // qwen35 (Qwen 3.5, 3.6, 3.8, Ornith): the qwen2 regex with [\p{L}\p{M}]+
    // in place of \p{L}+, so combining marks (Devanagari vowel signs and
    // viramas, Thai vowels and tones) ride inside the letter run and are
    // excluded from the symbol run; qwen2 (Qwen 3) splits at every mark
    else if (strcmp(pre, "qwen35") == 0) t->pre = TOK_PRE_QWEN35;
    // qwen4 (Qwen4, R22.11): the same split, the publisher's pat_str in
    // tokenization_qwen4.py (letter runs take \p{M}, which the symbol run
    // excludes; one digit a piece), encoded by tiktoken over tiktoken.model.
    // Unlike qwen35 it has no NFC step (tiktoken normalizes nothing; the
    // compatibility tokenizer.json's normalizer is null) and it reads a
    // vocabulary entry whole (ignore_merges, below). Checked against the
    // publisher's tokenize_segment(allow_special=False) by the R22.11 gate.
    else if (strcmp(pre, "qwen4") == 0) t->pre = TOK_PRE_QWEN35;
    else if (strcmp(pre, "smollm") == 0) t->pre = TOK_PRE_SMOLLM;
    // mellum2 (JetBrains Mellum2.x): Digits(individual_digits) then the GPT-2
    // byte-level regex, smollm's pre-tokenizer exactly
    else if (strcmp(pre, "mellum2") == 0) t->pre = TOK_PRE_SMOLLM;
    else if (strcmp(pre, "afmoe") == 0)  t->pre = TOK_PRE_AFMOE;
    else if (strcmp(pre, "flint") == 0)  t->pre = TOK_PRE_FLINT;
    else if (strcmp(pre, "deepseek-llm") == 0) t->pre = TOK_PRE_DEEPSEEK_LLM;
    else if (strcmp(pre, "tekken") == 0) t->pre = TOK_PRE_TEKKEN;
    else if (strcmp(pre, "tekken-num3") == 0 || strcmp(pre, "tekken-v15") == 0 ||
             strcmp(pre, "nemochonk") == 0) t->pre = TOK_PRE_TEKKEN_NUM3;
    else if (strcmp(pre, "kimi-k2") == 0 || strcmp(pre, "kimi") == 0)
        t->pre = TOK_PRE_KIMI_K2;
    // pixtral: llama.cpp's name for the Tekken regex with its Unicode letter
    // classes, the one TOK_PRE_TEKKEN implements; NVIDIA's Nemotron 3.5
    // Lightning ships it (its tokenizer.json carries exactly that regex).
    // Before this row the file took the GPT-2 split: "<p" became "<" + "p",
    // a 1000-byte README prompt 353 tokens against the publisher's 298, and
    // 571 of the 721 corpus strings matched the publisher's tokenizer; with
    // it, all 721 (2026-10-23). Its BOS default stays GPT-2's: the
    // publisher's post-processor adds none.
    else if (strcmp(pre, "pixtral") == 0) t->pre = TOK_PRE_TEKKEN;
    // Inkling 2's converter names the same o200k rule "inkling2".
    else if (strcmp(pre, "inkling2") == 0 || strcmp(pre, "llama4") == 0 ||
             strcmp(pre, "gpt-4o") == 0) t->pre = TOK_PRE_LLAMA4;
    else {
        t->pre = TOK_PRE_GPT2;
        // the name only chooses the split of a plain BPE vocabulary
        // (SentencePiece and gemma4's BPE-over-SPM never read it); an absent
        // key is the plain GPT-2 file and says nothing to report
        if (t->model == TOK_BPE && pre[0]) {
            size_t i = 0;
            for (; pre[i] && i < sizeof t->pre_unknown - 1; i++) {
                char c = pre[i];
                bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
                t->pre_unknown[i] = ok ? c : '?';
            }
            t->pre_unknown[i] = 0;
            fprintf(stderr, "tokenizer: pre '%s' unknown, GPT-2 split assumed "
                            "(text may tokenize differently from the publisher's tokenizer)\n",
                    t->pre_unknown);
        }
    }
    // a qwen35 file trained with the qwen2 split reads as qwen2, and says why
    // (not a qwen4 file: that name is its own publisher's tiktoken split)
    if (t->pre == TOK_PRE_QWEN35 && strcmp(pre, "qwen4") != 0) {
        const char *rule = qwen2_trained_rule(g);
        if (rule) {
            t->pre = TOK_PRE_QWEN2;
            fprintf(stderr, "tokenizer: %s was trained with the qwen2 split "
                            "(\\p{L}+, marks split from letters); the declared qwen35 "
                            "is read as qwen2\n", rule);
        }
    }
    // Qwen's tokenizer.json normalizes with NFC (Qwen2 through Qwen3.8, and
    // so Clef); stablelm2 shares the qwen2 split but not that normalizer
    t->nfc = strcmp(pre, "qwen2") == 0 || strcmp(pre, "qwen35") == 0 ||
             strcmp(pre, "k2-horizon") == 0;

    gguf_kv *toks = gguf_get(g, "tokenizer.ggml.tokens");
    if (!toks || toks->type != GGUF_T_ARR || toks->arr_type != GGUF_T_STR) {
        fprintf(stderr, "error: no tokenizer vocabulary in model\n");
        return false;
    }
    // arr_n is a 64-bit count straight out of the file; a value past INT_MAX
    // would wrap n_vocab negative and turn every `sizeof(x) * n_vocab` below
    // into a huge or negative allocation size.
    if (toks->arr_n > INT_MAX) {
        fprintf(stderr, "error: tokenizer vocabulary is implausibly large\n");
        return false;
    }
    t->n_vocab = (int)toks->arr_n;
    t->tokens = toks->arr_str;
    // The BPE families whose publishers' tokenizer.json sets "ignore_merges"
    // (tiktoken's rule: a pre-token that is itself a vocabulary entry is that
    // token, merges or not). The GGUF carries no key for it, so the split's
    // name decides, each read from the publisher's file: Llama 3
    // (Llama-3.2-3B-Instruct), Llama 4 and its gpt-4o-style relatives
    // (Llama-4-Scout, Muse-Glimmer-30B, gpt-oss-20b), Tekken (Mistral-Nemo,
    // Apertus, and Nemotron 3.5 Lightning as "pixtral") and LFM2.5-8B-A1B's
    // and 24B-A2B's 128,000-token vocabulary under "lfm2". The same name
    // covers LFM2.5-1.2B's and 350M's 65,536 tokens, whose tokenizer.json
    // leaves the flag off; there the rule changes nothing, because the only
    // entries its merges do not build whole are its 507 special and reserved
    // tokens, which no split yields as a pre-token. Qwen4 ("qwen4") sets it
    // too: tiktoken reads a vocabulary entry whole, and the compatibility
    // tokenizer.json says ignore_merges. Every other family here
    // leaves the flag off (granite, Qwen up to 3.8, MiniCPM5, Spark, K2-Horizon,
    // Mellum, Trinity, flint). Without it the merges built " l" + "äs" + "a"
    // where LFM2.5-8B's tokenizer reads " läsa" (7 of the gold corpus's 107
    // passages) and " Vi" + "ệ" + "t" for Llama 3's " Việt" (1 of the 721
    // corpus strings).
    t->ignore_merges = t->model == TOK_BPE &&
        (strcmp(pre, "llama-bpe") == 0 || strcmp(pre, "llama4") == 0 ||
         strcmp(pre, "gpt-4o") == 0 || strcmp(pre, "inkling2") == 0 ||
         strcmp(pre, "tekken") == 0 || t->pre == TOK_PRE_TEKKEN_NUM3 ||
         t->pre == TOK_PRE_KIMI_K2 ||
         strcmp(pre, "pixtral") == 0 || strcmp(pre, "lfm2") == 0 ||
         strcmp(pre, "qwen4") == 0);
    // Qwen4's content rule: its encoder reads a control spelling in text as
    // text (tokenization_qwen4.py, tokenize_segment(allow_special=False)), in
    // message content and in raw text alike
    t->literal_controls = t->model == TOK_BPE && strcmp(pre, "qwen4") == 0;

    gguf_kv *scores = gguf_get(g, "tokenizer.ggml.scores");
    if (scores && scores->type == GGUF_T_ARR && scores->arr_type == GGUF_T_F32 &&
        (int)scores->arr_n == t->n_vocab) {
        t->scores = malloc(sizeof(float) * (size_t)t->n_vocab);
        if (!t->scores) return false;
        memcpy(t->scores, scores->arr_raw, sizeof(float) * (size_t)t->n_vocab);
    }
    gguf_kv *tty = gguf_get(g, "tokenizer.ggml.token_type");
    if (tty && tty->type == GGUF_T_ARR && tty->arr_type == GGUF_T_I32 &&
        (int)tty->arr_n == t->n_vocab) {
        t->ttype = malloc(sizeof(int32_t) * (size_t)t->n_vocab);
        if (!t->ttype) return false;
        memcpy(t->ttype, tty->arr_raw, sizeof(int32_t) * (size_t)t->n_vocab);
    }

    t->bos_id = (int)gguf_get_u32(g, "tokenizer.ggml.bos_token_id", 1);
    t->eos_id = (int)gguf_get_u32(g, "tokenizer.ggml.eos_token_id", 2);
    t->unk_id = (int)gguf_get_u32(g, "tokenizer.ggml.unknown_token_id", -1u);
    if (!special_id_ok(t, "tokenizer.ggml.bos_token_id", t->bos_id) ||
        !special_id_ok(t, "tokenizer.ggml.eos_token_id", t->eos_id) ||
        !special_id_ok(t, "tokenizer.ggml.unknown_token_id", t->unk_id))
        return false;
    // No llama.cpp converter writes this key; some publishers' converters do
    // (flint's lists <|user|>, <|observation|> and <|developer|> beside
    // <|end_of_text|>). An id outside the vocabulary refuses the file, as a
    // bad eos id does.
    gguf_kv *eog = gguf_get(g, "tokenizer.ggml.eog_token_ids");
    if (eog && eog->type == GGUF_T_ARR &&
        (eog->arr_type == GGUF_T_I32 || eog->arr_type == GGUF_T_U32)) {
        if (eog->arr_n > TOK_EOG_MAX) {
            fprintf(stderr, "error: tokenizer.ggml.eog_token_ids lists %llu ids; "
                    "at most %d are supported\n",
                    (unsigned long long)eog->arr_n, TOK_EOG_MAX);
            return false;
        }
        for (uint64_t i = 0; i < eog->arr_n; i++) {
            int32_t id;
            memcpy(&id, (const char *)eog->arr_raw + i * 4, 4);
            if (id < 0 || id >= t->n_vocab) {
                fprintf(stderr, "error: tokenizer.ggml.eog_token_ids holds %d, "
                        "outside the %d-token vocabulary\n", id, t->n_vocab);
                return false;
            }
            t->eog_ids[t->n_eog++] = id;
        }
    }
    // A file that does not say whether to prepend BOS gets what its family's
    // own tokenizer does: SentencePiece vocabularies, and the two BPE families
    // whose publishers' tokenizers prepend it, Llama 3 (<|begin_of_text|>,
    // tokenizer.ggml.pre "llama-bpe") and Mistral's Tekken (<s>). Llama 3
    // conversions commonly carry no add_bos_token key, and reading that as
    // "no BOS" ran their chat and raw prompts without the token the model
    // always saw first (the chat template leaves BOS to the tokenizer);
    // llama.cpp reads a missing key the same way. An explicit key wins.
    // LFM2's tokenizer.json prepends <|startoftext|> too (its post-processor
    // is a TemplateProcessing of `<|startoftext|> $A`), and LFM2.5-24B-A2B's
    // GGUF carries no add_bos_token key.
    bool bos_default = t->model == TOK_SPM ||
                       (t->model == TOK_BPE && (strcmp(pre, "llama-bpe") == 0 ||
                                                strcmp(pre, "tekken") == 0 ||
                                                t->pre == TOK_PRE_TEKKEN_NUM3 ||
                                                strcmp(pre, "lfm2") == 0));
    t->add_bos = gguf_get_bool(g, "tokenizer.ggml.add_bos_token", bos_default);
    // minicpm5: the publisher's tokenizer.json prepends <s> to every encode
    // (its post_processor is a TemplateProcessing of `<s> $A`), and the chat
    // template opens with `{{- bos_token }}`; the file's add_bos_token=false
    // is the converter's copy of a tokenizer_config flag that governs the
    // slow tokenizer, not the one the publisher ships. The model saw <s>
    // first in every prompt, so the artifact's flag yields to the
    // publisher's tokenizer here, and the template leaves BOS to the
    // tokenizer as every family does (template-conformance allowlist
    // minicpm5/bos).
    if (strcmp(pre, "minicpm5") == 0) t->add_bos = true;
    // k2-horizon: the same case. IFM's tokenizer.json prepends
    // <|ifm|begin_of_text|> (a TemplateProcessing of `BOS $A`) and the GGUF
    // template opens with `{{- bos_token }}`, while the GGUF carries no
    // add_bos_token key, which the BPE default reads as no BOS.
    if (strcmp(pre, "k2-horizon") == 0) t->add_bos = true;
    t->add_space_prefix = gguf_get_bool(g, "tokenizer.ggml.add_space_prefix", true);
    t->add_eos = gguf_get_bool(g, "tokenizer.ggml.add_eos_token", false);

    if (!hmap_init(&t->vocab, (size_t)t->n_vocab)) return false;
    for (int i = 0; i < t->n_vocab; i++)
        hmap_put(&t->vocab, t->tokens[i].s, t->tokens[i].n, i);

    // Many conversions (TheBloke's GGUFs among them) write all-zero scores and
    // put the ordering in tokenizer.ggml.merges instead. Without this, every
    // score ties and "llama" encodes as "▁llam"+"a" instead of "▁ll"+"ama".
    // Models that carry neither usable scores nor merges are left as they were.
    if (t->model == TOK_SPM && spm_scores_degenerate(t) &&
        !spm_scores_from_merges(t, g))
        return false;

    // special tokens (control + user-defined) for input parsing
    t->special_ids = malloc(sizeof(int) * (size_t)t->n_vocab);
    if (!t->special_ids) return false;
    for (int i = 0; i < t->n_vocab; i++) {
        int tt = t->ttype ? t->ttype[i] : TT_NORMAL;
        if ((tt == TT_CONTROL || tt == TT_USER_DEFINED) && t->tokens[i].n > 0)
            t->special_ids[t->n_special++] = i;
    }
    if (!sort_specials(t)) return false;
    if (!bucket_specials(t)) return false;

    if (t->model == TOK_BPE || t->model == TOK_BPE_SPM) {
        // GPT-2 byte <-> unicode mapping (unused by BPE_SPM, harmless)
        for (int i = 0; i < 512; i++) t->u2b[i] = -1;
        int n = 0;
        for (int b = 0; b < 256; b++) {
            int keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
                       (b >= 0xAE && b <= 0xFF);
            int cp = keep ? b : 256 + n++;
            t->b2u[b] = cp;
            t->u2b[cp] = b;
        }
        // merge ranks
        gguf_kv *mg = gguf_get(g, "tokenizer.ggml.merges");
        if (!mg || mg->type != GGUF_T_ARR || mg->arr_type != GGUF_T_STR) {
            fprintf(stderr, "error: BPE tokenizer has no merges\n");
            return false;
        }
        if (!hmap_init(&t->merges, mg->arr_n)) return false;
        for (uint64_t i = 0; i < mg->arr_n; i++)
            hmap_put(&t->merges, mg->arr_str[i].s, mg->arr_str[i].n, (int)i);
        tok_repair_control_merges(t, mg);
    }
    return true;
}

void tokenizer_free(tokenizer *t) {
    free(t->scores);
    free(t->ttype);
    free(t->vocab.e);
    free(t->merges.e);
    free(t->merges_buf);
    free(t->special_ids);
    memset(t, 0, sizeof(*t));
}

// ---------------------------------------------------------------- SPM encode

// greedy highest-score bigram merging over a doubly linked symbol list
typedef struct { int start, len, prev, next; } sym_t;

// ------------------------------------------------------- merge candidates
//
// Both merge loops used to rescan every adjacent pair after every merge, which
// is O(n^2) in the length of one segment — and a segment is not a word. The
// SentencePiece path never splits at all, and the gemma-4 BPE path splits only
// on newline runs, so one long line is one unit. Measured on 4,000 characters
// of ordinary prose in a single line: 31 ms on the certified European
// SentencePiece models, 62 ms on gemma-4-E4B, against 0.31 ms on Qwen2.5,
// whose GPT-2 pre-tokenizer hands these loops a word at a time. At 16,000
// characters gemma-4 took 940 ms. Nine of the fourteen models on the bench box
// are affected, including five of the six certified European ones.
//
// The queue makes it O(n log n) and is required to be EXACT: the tokenizer
// feeds ids to the model, so any change of output would invalidate every
// greedy_reference certification. Ordering therefore reproduces the old scan
// exactly — best key first, and on a tie the leftmost pair, because the old
// loops compared with a strict `>` / `<` while walking left to right.
//
// `key` is "smaller is better": the negated piece score for SentencePiece, the
// merge rank for BPE. Ranks are far below 2^24 so a float holds them exactly.
typedef struct { float key; int l, r, len_l, len_r; } mcand;

static bool mc_better(const mcand *a, const mcand *b) {
    if (a->key != b->key) return a->key < b->key;
    return a->l < b->l;
}

// The queue starts in a fixed buffer. A GPT-2 style pre-tokenizer hands these
// loops a word at a time — three or four symbols — and for those the malloc
// was the whole cost: the first measured version of this change was 20% SLOWER
// on Qwen2.5 and gpt-oss while being 80x faster on gemma-4. Nothing allocates
// until a segment actually produces more candidates than fit here.
// Below this many symbols the rescan wins outright: a GPT-2 pre-tokenizer
// hands these loops three or four symbols, where the queue's push/pop
// bookkeeping costs more than re-reading every pair. Measured on a 4,000-char
// prompt: Qwen2.5 0.31 ms rescan against 0.39 ms queue. Both paths are
// verified byte-identical over the differential corpus, so which one runs is
// purely a cost decision.
#define MERGE_QUEUE_MIN 24
#define MH_FIXED 64

// Test hook: force the rescan (0) or the queue (1) regardless of segment
// length; -1 restores the length rule. The two paths are required to agree on
// every input, and tests/test_tokenizer_merge.c is that requirement -- without
// a way to run both on one binary the only gate would be a diff against an old
// build, which nobody runs.
static int g_merge_force = -1;
void tok_merge_force(int on) { g_merge_force = on; }
static bool use_merge_queue(int n_sym) {
    return g_merge_force >= 0 ? g_merge_force != 0 : n_sym >= MERGE_QUEUE_MIN;
}
typedef struct { mcand *e; int n, cap; mcand fixed[MH_FIXED]; } mheap;

static void mh_init(mheap *h) { h->e = h->fixed; h->n = 0; h->cap = MH_FIXED; }
static void mh_free(mheap *h) { if (h->e != h->fixed) free(h->e); }

static bool mh_push(mheap *h, mcand c) {
    if (h->n == h->cap) {
        int cap = h->cap * 2;
        mcand *e;
        if (h->e == h->fixed) {
            e = malloc(sizeof(mcand) * (size_t)cap);
            if (e) memcpy(e, h->fixed, sizeof(mcand) * (size_t)h->n);
        } else {
            e = realloc(h->e, sizeof(mcand) * (size_t)cap);
        }
        if (!e) return false;
        h->e = e;
        h->cap = cap;
    }
    int i = h->n++;
    h->e[i] = c;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (!mc_better(&h->e[i], &h->e[p])) break;
        mcand tmp = h->e[p]; h->e[p] = h->e[i]; h->e[i] = tmp;
        i = p;
    }
    return true;
}

static bool mh_pop(mheap *h, mcand *out) {
    if (h->n == 0) return false;
    *out = h->e[0];
    h->e[0] = h->e[--h->n];
    for (int i = 0;;) {
        int a = 2 * i + 1, b = a + 1, best = i;
        if (a < h->n && mc_better(&h->e[a], &h->e[best])) best = a;
        if (b < h->n && mc_better(&h->e[b], &h->e[best])) best = b;
        if (best == i) break;
        mcand tmp = h->e[best]; h->e[best] = h->e[i]; h->e[i] = tmp;
        i = best;
    }
    return true;
}

// A popped candidate is stale when either side has since been merged into
// something longer. Lengths grow strictly and indices never move, so the pair
// plus the two lengths it was pushed with identifies it uniquely — which is
// what lets superseded entries stay in the queue instead of being hunted down.
//
// That holds only because an ABSORBED symbol has its length zeroed. Absorbing
// updates the surviving left symbol and leaves the right one untouched, so a
// symbol that was itself swallowed as somebody's right-hand side would keep
// both its old length and its old `next` — and a candidate naming it would
// still pass this test and then merge a symbol no longer in the list. The
// rescanning loops this replaced could not hit that, because they only ever
// looked at symbols they could reach. Caught by the differential harness on
// EuroLLM, where "  index." tokenized as three ids instead of two.
#define MC_LIVE_SYM(c, SYM) \
    ((SYM)[(c).l].next == (c).r && (SYM)[(c).l].len == (c).len_l && \
     (SYM)[(c).r].len == (c).len_r)
#define MC_LIVE(c, LN, NEXT) \
    ((NEXT)[(c).l] == (c).r && (LN)[(c).l] == (c).len_l && (LN)[(c).r] == (c).len_r)

// The score floor the old scan started from. A piece that is no merge's result
// carries -FLT_MAX (see spm_scores_from_merges) and must never be merged;
// the old loop excluded it by initialising best_score to -1e30f, so the same
// constant is the admission test here.
#define SPM_SCORE_FLOOR (-1e30f)

static bool spm_push_pair(tokenizer *t, const char *text, const sym_t *sym,
                          mheap *h, int l) {
    if (l < 0) return true;
    int r = sym[l].next;
    if (r < 0) return true;
    int id = hmap_get(&t->vocab, text + sym[l].start, sym[l].len + sym[r].len);
    if (id < 0 || !(t->scores[id] > SPM_SCORE_FLOOR)) return true;
    mcand c = { -t->scores[id], l, r, sym[l].len, sym[r].len };
    return mh_push(h, c);
}

static int spm_encode(tokenizer *t, const char *text, size_t n,
                      int32_t *out, int cap, int n_out) {
    if (n == 0) return n_out;
    if (n > SIZE_MAX / sizeof(sym_t) - 1) { tls_encode_oom = true; return n_out; }
    sym_t *sym = malloc(sizeof(sym_t) * (n + 1));
    if (!sym) { tls_encode_oom = true; return n_out; }  // signalled via t; tok_encode returns -1
    int n_sym = 0;
    for (size_t i = 0; i < n; ) {
        int l = u8_len((uint8_t)text[i]);
        if ((size_t)(i + l) > n) l = 1;
        sym[n_sym] = (sym_t){ (int)i, l, n_sym - 1, n_sym + 1 };
        n_sym++;
        i += l;
    }
    if (n_sym > 0) sym[n_sym - 1].next = -1;

    // With no scores the old scan could never select a pair, so nothing merges.
    if (t->scores && !use_merge_queue(n_sym)) {
        for (;;) {
            float best_score = SPM_SCORE_FLOOR;
            int best = -1;
            for (int i = 0; i != -1 && sym[i].next != -1; i = sym[i].next) {
                int j = sym[i].next;
                int id = hmap_get(&t->vocab, text + sym[i].start,
                                  sym[i].len + sym[j].len);
                if (id >= 0 && t->scores[id] > best_score) {
                    best_score = t->scores[id];
                    best = i;
                }
            }
            if (best < 0) break;
            int j = sym[best].next;
            sym[best].len += sym[j].len;
            sym[best].next = sym[j].next;
            if (sym[j].next != -1) sym[sym[j].next].prev = best;
        }
    } else if (t->scores) {
        mheap h;
        mh_init(&h);
        bool oom = false;
        for (int i = 0; i != -1 && sym[i].next != -1; i = sym[i].next)
            if (!spm_push_pair(t, text, sym, &h, i)) { oom = true; break; }
        mcand c;
        while (!oom && mh_pop(&h, &c)) {
            if (!MC_LIVE_SYM(c, sym)) continue;   // superseded by an earlier merge
            int j = sym[c.l].next;
            sym[c.l].len += sym[j].len;
            sym[c.l].next = sym[j].next;
            if (sym[j].next != -1) sym[sym[j].next].prev = c.l;
            sym[j].len = 0;               // absorbed: fails MC_LIVE from here on
            // only the merged symbol's two neighbours are new pairs
            if (!spm_push_pair(t, text, sym, &h, sym[c.l].prev) ||
                !spm_push_pair(t, text, sym, &h, c.l)) { oom = true; break; }
        }
        mh_free(&h);
        if (oom) { free(sym); tls_encode_oom = true; return n_out; }
    }

    for (int i = 0; i != -1; i = sym[i].next) {
        int id = hmap_get(&t->vocab, text + sym[i].start, sym[i].len);
        if (id >= 0) {
            if (n_out < cap) out[n_out++] = id;
        } else {
            // byte fallback
            for (int b = 0; b < sym[i].len; b++) {
                char name[8];
                snprintf(name, sizeof(name), "<0x%02X>", (uint8_t)text[sym[i].start + b]);
                int bid = hmap_get(&t->vocab, name, 6);
                if (bid < 0) bid = t->unk_id;
                if (bid >= 0 && n_out < cap) out[n_out++] = bid;
            }
        }
    }
    free(sym);
    return n_out;
}

static int spm_encode_text(tokenizer *t, const char *text, size_t n,
                           int32_t *out, int cap, int n_out, bool first_segment) {
    // replace ' ' with U+2581, optionally prefix a space
    if (n > (SIZE_MAX - 4) / 3) { tls_encode_oom = true; return n_out; }
    char *buf = malloc(n * 3 + 4);
    if (!buf) { tls_encode_oom = true; return n_out; }
    size_t m = 0;
    if (t->add_space_prefix && first_segment && n > 0) {
        memcpy(buf + m, "\xE2\x96\x81", 3); m += 3;
    }
    for (size_t i = 0; i < n; i++) {
        if (text[i] == ' ') { memcpy(buf + m, "\xE2\x96\x81", 3); m += 3; }
        else buf[m++] = text[i];
    }
    n_out = spm_encode(t, buf, m, out, cap, n_out);
    free(buf);
    return n_out;
}

// ---------------------------------------------------------------- BPE encode

// The code-point classes every split's regex is written in: \p{L} by its
// subcategories, \p{M}, \p{N} and \s. ASCII is decided here; from U+0080
// up, src/unicode_classes.h (scripts/gen-unicode-classes.py) holds the
// Unicode database's answer, checked code point by code point against the
// reference tokenizer's own regex engine. Until 2026-10-30 these were ranges
// written by hand, with every code point above U+007F a letter unless a
// listed block said otherwise: full-width punctuation ("："), U+FEFF, the
// Arabic-Indic digits and most combining marks read as letters, and
// "：“", "）\n" and "\uFEFF//" split where the publishers' tokenizers keep
// one pre-token (docs/compat-reports/unicode-classes-2026-10-30/README.md).
static int uc_class(uint32_t c) {
    size_t lo = 0, hi = sizeof uc_ranges / sizeof *uc_ranges;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (c < uc_ranges[mid][0]) hi = mid;
        else if (c > uc_ranges[mid][1]) lo = mid + 1;
        else return (int)uc_ranges[mid][2];
    }
    return UC_OTHER;
}

static bool uc_is_letter(int k) {
    return k == UC_LU || k == UC_LL || k == UC_LT || k == UC_LM || k == UC_LO;
}

static int cp_class(uint32_t c) {
    // 0 = letter (\p{L}), 1 = number (\p{N}), 2 = other (marks, punctuation,
    // symbols, controls, unassigned), 3 = whitespace (\s)
    if (c < 0x80) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C)
            return 3;
        if (c >= '0' && c <= '9') return 1;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 0;
        return 2;
    }
    int k = uc_class(c);
    return uc_is_letter(k) ? 0 : (k == UC_ND || k == UC_N) ? 1 : k == UC_Z ? 3 : 2;
}

static bool cp_mark(uint32_t c)   { return c >= 0x80 && uc_class(c) == UC_M; }
// \p{Nd}, the decimal digits (afmoe groups only these by three)
static bool cp_decimal(uint32_t c) {
    return c < 0x80 ? (c >= '0' && c <= '9') : uc_class(c) == UC_ND;
}
// [\p{P}\p{S}]: every printable ASCII character that is not a letter or a
// digit is one or the other
static bool cp_punct_sym(uint32_t c) {
    if (c < 0x80) return c > 0x20 && c < 0x7F && !((c >= '0' && c <= '9') ||
                                                    (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'));
    int k = uc_class(c);
    return k == UC_P || k == UC_S;
}
static bool cp_letter(uint32_t c) { return cp_class(c) == 0; }
static bool cp_digit(uint32_t c)  { return cp_class(c) == 1; }
static bool cp_space(uint32_t c)  { return cp_class(c) == 3; }
// \p{L} and \p{N} both excluded, i.e. the regex's [^\s\p{L}\p{N}] class
static bool cp_other(uint32_t c)  { return !cp_space(c) && !cp_letter(c) && !cp_digit(c); }

// case-insensitive 's 't 're 've 'm 'll 'd, as (?i:...) in the newer regexes
static int contraction_len(const uint32_t *cp, int i, int ncp) {
    if (i < 0 || i >= ncp || cp[i] != '\'' || i + 1 >= ncp) return 0;
    uint32_t a = cp[i + 1] | 32, b = (i + 2 < ncp) ? (cp[i + 2] | 32) : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

// One pre-token of the newer BPE regex, returning the end index:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,max_digits}
//   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// marks_join: the letter class is [\p{L}\p{M}] (qwen35's regex) instead of
// \p{L}, so a combining mark extends the run it follows and never starts a
// symbol run; the leading-character clause is unchanged (a mark may still
// lead, being [^\r\n\p{L}\p{N}]).
// digit_ends: the digit groups were split off BEFORE this regex ran (MiniCPM5
// applies \p{N}{1,3} as its own first pass), so a digit is the end of the
// piece this regex sees and `\s+(?!\S)` keeps a whitespace run that ends at
// one entire instead of leaving its last space to the digit.
// The two character classes of pre_split_next, with its marks_join rule.
static inline bool run_letter(uint32_t c, bool marks_join) {
    return cp_letter(c) || (marks_join && cp_mark(c));
}
static inline bool run_other(uint32_t c, bool marks_join) {
    return !cp_space(c) && !run_letter(c, marks_join) && !cp_digit(c);
}

static int pre_split_next(const uint32_t *cp, int i, int ncp, int max_digits,
                          bool marks_join, bool digit_ends) {
    int adv = contraction_len(cp, i, ncp);
    if (adv) return i + adv;

    // a single non-letter, non-digit, non-newline character may lead a letter run
    if (!cp_letter(cp[i]) && !cp_digit(cp[i]) && cp[i] != '\r' && cp[i] != '\n' &&
        i + 1 < ncp && run_letter(cp[i + 1], marks_join)) {
        int j = i + 1;
        while (j < ncp && run_letter(cp[j], marks_join)) j++;
        return j;
    }
    if (run_letter(cp[i], marks_join)) {
        int j = i;
        while (j < ncp && run_letter(cp[j], marks_join)) j++;
        return j;
    }
    if (cp_digit(cp[i])) {
        int j = i;
        while (j < ncp && cp_digit(cp[j]) && j - i < max_digits) j++;
        return j;
    }
    {   // optional leading space, then a run of symbols/punctuation
        int j = (cp[i] == ' ' && i + 1 < ncp && run_other(cp[i + 1], marks_join)) ? i + 1 : i;
        if (j < ncp && run_other(cp[j], marks_join)) {
            while (j < ncp && run_other(cp[j], marks_join)) j++;
            while (j < ncp && (cp[j] == '\r' || cp[j] == '\n')) j++;
            return j;
        }
    }
    {
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        // \s*[\r\n]+ runs through the last newline of the whitespace run, so
        // "\n\n" stays one pre-token; trailing spaces after it split off
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        // \s+(?!\S) keeps a trailing space for the next pre-token, unless
        // that pre-token is a digit group already split off (digit_ends)
        if (j < ncp && j - i > 1 && !(digit_ends && cp_digit(cp[j]))) j--;
        return j;
    }
}


// One pre-token of the original GPT-2 regex, bounded by end so a caller can
// restrict it to a segment:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// The contractions are case-sensitive here, unlike the newer (?i:...) regexes.
// The GPT-2 regex's classes: \p{L}, \p{N}, [^\s\p{L}\p{N}] and \s. The
// same cp_letter the llama3 rule uses, so symbols (U+2019 RIGHT SINGLE
// QUOTATION MARK in "don’t") and combining marks (Devanagari vowel signs and
// viramas) are [^\s\p{L}\p{N}], not letters: the raw cp_class glued them onto
// the adjacent letter run and granite 4.2 (pre "granite-docling", llama.cpp's
// plain GPT-2 rule) tokenized "’s" and "नमस्ते" differently from the reference.
static int gpt2_class(uint32_t c) {
    if (cp_space(c)) return 3;
    if (cp_digit(c)) return 1;
    if (cp_letter(c)) return 0;
    return 2;
}

static int gpt2_split_next(const uint32_t *cp, int i, int end) {
    if (cp[i] == '\'' && i + 1 < end) {
        uint32_t a = cp[i + 1], b = (i + 2 < end) ? cp[i + 2] : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
            (a == 'l' && b == 'l')) return i + 3;
    }
    // an optional leading space joins a run of a single class
    int j = (cp[i] == ' ' && i + 1 < end && gpt2_class(cp[i + 1]) != 3) ? i + 1 : i;
    if (gpt2_class(cp[j]) != 3) {
        int cls = gpt2_class(cp[j]);
        int k = j;
        while (k < end && gpt2_class(cp[k]) == cls) k++;
        return k;
    }
    // \s+(?!\S) hands the final whitespace character to the next pre-token,
    // whatever that character is: "\t\tx" is "\t", "\t", "x", not "\t\t", "x"
    int k = i;
    while (k < end && gpt2_class(cp[k]) == 3) k++;
    if (k < end && k - i > 1) k--;
    return k;
}

// ---------------------------------------------------------------- tekken
//
// The tekken regex is the split rule here that distinguishes upper from
// lower case, so it reads the letter subcategories:
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//
// \p{M} is in both classes, so a Devanagari virama or a Thai vowel sign stays
// INSIDE the run (नमस्ते, हिन्दी and สวัสดี). A caseless letter (\p{Lo},
// \p{Lm}) is in both too, and behaves like the plain \p{L}+ of the other
// families. Before the generated table the case was read from hand-written
// ranges for Latin, Greek and Cyrillic, every other cased script (Armenian,
// Georgian, Cherokee, Latin Extended-B, Coptic) reading as caseless.
static bool cp_letter_upperish(uint32_t c) {   // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    if (c < 0x80) return c >= 'A' && c <= 'Z';
    int k = uc_class(c);
    return k == UC_LU || k == UC_LT || k == UC_LM || k == UC_LO || k == UC_M;
}
static bool cp_letter_lowerish(uint32_t c) {   // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    if (c < 0x80) return c >= 'a' && c <= 'z';
    int k = uc_class(c);
    return k == UC_LL || k == UC_LM || k == UC_LO || k == UC_M;
}

// The two letter alternatives of the tekken regex, tried in order at i:
//   [^\r\n\p{L}\p{N}]? [upperish]* [lowerish]+
//   [^\r\n\p{L}\p{N}]? [upperish]+ [lowerish]*
// Returns the end index, or i if neither matches.
//
// This is what makes tekken split on case: "camelCase" is camel|Case and
// "XMLHttpRequest" is XMLHttp|Request, where every other family in the lineup
// takes the whole run as one pre-token. Caseless scripts are unaffected,
// because a caseless letter satisfies both classes.
// [U]*[L]+ from s: the greedy U* gives characters back until an L can
// follow, so " 亚洲AV" (two caseless letters, two capitals) is " 亚洲" then
// "AV", as the publishers' regex engines read it. Returns s if no L is
// reachable.
static int case_run_alt1(const uint32_t *cp, int s, int ncp) {
    int u = s;
    while (u < ncp && cp_letter_upperish(cp[u])) u++;
    for (int p = u; p >= s; p--) {
        if (p < ncp && cp_letter_lowerish(cp[p])) {
            int q = p;
            while (q < ncp && cp_letter_lowerish(cp[q])) q++;
            return q;
        }
    }
    return s;
}
// [U]+[L]* from s, or s
static int case_run_alt2(const uint32_t *cp, int s, int ncp) {
    int u = s;
    while (u < ncp && cp_letter_upperish(cp[u])) u++;
    if (u == s) return s;
    while (u < ncp && cp_letter_lowerish(cp[u])) u++;
    return u;
}
static int tekken_letters(const uint32_t *cp, int i, int ncp) {
    // In the regex's order: each alternative with the optional leading
    // character, then without it. A mark can be both that character and a
    // letter-class one, so the order decides "҃AV" ("҃" alone, then "AV").
    bool lead = !cp_letter(cp[i]) && !cp_digit(cp[i]) && cp[i] != '\r' &&
                cp[i] != '\n' && i + 1 < ncp;
    int e;
    if (lead && (e = case_run_alt1(cp, i + 1, ncp)) > i + 1) return e;
    if ((e = case_run_alt1(cp, i, ncp)) > i) return e;
    if (lead && (e = case_run_alt2(cp, i + 1, ncp)) > i + 1) return e;
    if ((e = case_run_alt2(cp, i, ncp)) > i) return e;
    return i;
}

// One pre-token of the tekken regex (Mistral's tokenizer v3/v7 and Apertus):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// Three things separate it from the llama3/qwen2 regex handled by
// pre_split_next: no contraction alternative (so "it's" is it|'s only because
// ' leads the letter run, and "it'S" is it|'S rather than it|'|S), single
// digits, and '/' joins the trailing run of a punctuation pre-token so that
// "//" in a comment or a URL path does not split away from its newline.
static int tekken_split_next(const uint32_t *cp, int i, int ncp) {
    int adv = tekken_letters(cp, i, ncp);
    if (adv > i) return adv;

    if (cp_digit(cp[i])) return i + 1;              // \p{N}, one digit at a time

    {   // optional leading space, then a run of symbols/punctuation
        int j = (cp[i] == ' ' && i + 1 < ncp && cp_other(cp[i + 1])) ? i + 1 : i;
        if (j < ncp && cp_other(cp[j])) {
            while (j < ncp && cp_other(cp[j])) j++;
            // [\r\n/]* -- '/' here, not in the llama3/qwen2 form
            while (j < ncp && (cp[j] == '\r' || cp[j] == '\n' || cp[j] == '/')) j++;
            return j;
        }
    }
    {   // \s*[\r\n]+ | \s+(?!\S) | \s+ -- identical to the other newer regexes
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        if (j < ncp && j - i > 1) j--;
        return j;
    }
}

// Tekken v15 / n4-v6 (NemoChonk): identical to tekken_split_next except digit
// runs group from the right in threes (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}),
// so a run of length L takes L%3 (or 3 when L%3 == 0) digits at its front.
static int tekken_num3_split_next(const uint32_t *cp, int i, int ncp) {
    int adv = tekken_letters(cp, i, ncp);
    if (adv > i) return adv;
    if (cp_digit(cp[i])) {
        int j = i + 1;
        while (j < ncp && cp_digit(cp[j])) j++;
        int rem = (j - i) % 3;
        return i + (rem ? rem : 3);
    }
    return tekken_split_next(cp, i, ncp);
}

// Moonshot Kimi K2 / Kimi-Linear / Kimi-K3 (TikTokenTokenizer.pat_str):
//   [\p{Han}]+
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
static bool cp_kimi_han(uint32_t c) {
    return (c >= 0x2E80 && c <= 0x2E99) ||
           (c >= 0x2E9B && c <= 0x2EF3) ||
           (c >= 0x2F00 && c <= 0x2FD5) ||
           c == 0x3005 || c == 0x3007 ||
           (c >= 0x3021 && c <= 0x3029) ||
           (c >= 0x3038 && c <= 0x303B) ||
           (c >= 0x3400 && c <= 0x4DBF) ||
           (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0xF900 && c <= 0xFA6D) ||
           (c >= 0xFA70 && c <= 0xFAD9) ||
           (c >= 0x16FE2 && c <= 0x16FE3) ||
           (c >= 0x16FF0 && c <= 0x16FF6) ||
           (c >= 0x20000 && c <= 0x2A6DF) ||
           (c >= 0x2A700 && c <= 0x2B81E) ||
           (c >= 0x2B820 && c <= 0x2CEAD) ||
           (c >= 0x2CEB0 && c <= 0x2EBE0) ||
           (c >= 0x2EBF0 && c <= 0x2EE5D) ||
           (c >= 0x2F800 && c <= 0x2FA1D) ||
           (c >= 0x30000 && c <= 0x3134A) ||
           (c >= 0x31350 && c <= 0x33479);
}
static int kimi_case_alt1(const uint32_t *cp, int s, int ncp) {
    int u = s;
    while (u < ncp && cp_letter_upperish(cp[u]) && !cp_kimi_han(cp[u])) u++;
    for (int p = u; p >= s; p--) {
        if (p < ncp && cp_letter_lowerish(cp[p]) && !cp_kimi_han(cp[p])) {
            int q = p;
            while (q < ncp && cp_letter_lowerish(cp[q]) && !cp_kimi_han(cp[q])) q++;
            return q;
        }
    }
    return s;
}
static int kimi_case_alt2(const uint32_t *cp, int s, int ncp) {
    int u = s;
    while (u < ncp && cp_letter_upperish(cp[u]) && !cp_kimi_han(cp[u])) u++;
    if (u == s) return s;
    while (u < ncp && cp_letter_lowerish(cp[u]) && !cp_kimi_han(cp[u])) u++;
    return u;
}
static int kimi_k2_split_next(const uint32_t *cp, int i, int ncp) {
    if (cp_kimi_han(cp[i])) {
        int j = i + 1;
        while (j < ncp && cp_kimi_han(cp[j])) j++;
        return j;
    }
    {
        bool lead = !cp_letter(cp[i]) && !cp_digit(cp[i]) && cp[i] != '\r' &&
                    cp[i] != '\n' && i + 1 < ncp;
        int e;
        if (lead && (e = kimi_case_alt1(cp, i + 1, ncp)) > i + 1)
            return e + contraction_len(cp, e, ncp);
        if ((e = kimi_case_alt1(cp, i, ncp)) > i)
            return e + contraction_len(cp, e, ncp);
        if (lead && (e = kimi_case_alt2(cp, i + 1, ncp)) > i + 1)
            return e + contraction_len(cp, e, ncp);
        if ((e = kimi_case_alt2(cp, i, ncp)) > i)
            return e + contraction_len(cp, e, ncp);
    }
    if (cp_digit(cp[i])) {
        int j = i;
        while (j < ncp && cp_digit(cp[j]) && j - i < 3) j++;
        return j;
    }
    {
        int j = (cp[i] == ' ' && i + 1 < ncp && cp_other(cp[i + 1])) ? i + 1 : i;
        if (j < ncp && cp_other(cp[j])) {
            while (j < ncp && cp_other(cp[j])) j++;
            while (j < ncp && (cp[j] == '\r' || cp[j] == '\n')) j++;
            return j;
        }
    }
    {
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        if (j < ncp && j - i > 1) j--;
        return j;
    }
}


// One pre-token of the o200k-family regex (llama.cpp maps pre "llama4" onto
// PRE_TYPE_GPT4O; Muse Glimmer ships this):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// The letter alternatives are exactly tekken's (case-transition splitting),
// with the contraction attached as a SUFFIX of the letter run — not a leading
// alternative as in llama3, so "it's" stays one pre-token here where llama3
// gives it|'s. Digits run to three like llama3, and '/' joins the punctuation
// tail like tekken.
static int llama4_split_next(const uint32_t *cp, int i, int ncp) {
    int adv = tekken_letters(cp, i, ncp);
    if (adv > i) {
        int c = contraction_len(cp, adv, ncp);   // (?i:...) — already caseless
        return adv + c;
    }

    if (cp_digit(cp[i])) {
        int j = i;
        while (j < ncp && cp_digit(cp[j]) && j - i < 3) j++;
        return j;
    }

    {   // optional leading space, then a run of symbols/punctuation
        int j = (cp[i] == ' ' && i + 1 < ncp && cp_other(cp[i + 1])) ? i + 1 : i;
        if (j < ncp && cp_other(cp[j])) {
            while (j < ncp && cp_other(cp[j])) j++;
            while (j < ncp && (cp[j] == '\r' || cp[j] == '\n' || cp[j] == '/')) j++;
            return j;
        }
    }
    {   // \s*[\r\n]+ | \s+(?!\S) | \s+
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        if (j < ncp && j - i > 1) j--;
        return j;
    }
}


// afmoe (Arcee Trinity) composes three passes (llama.cpp
// unicode_regex_split_custom_afmoe + llama-vocab.cpp pre "afmoe"), folded
// into one scanner because earlier passes only ever produce fragments the
// main regex cannot re-merge:
//   1. every maximal digit run splits into groups of three FROM THE RIGHT
//      (1234567 -> 1|234|567): first group len%3 (if nonzero), then threes;
//   2. script runs are isolated, each of one group (the tokenizer.json's
//      alternation: CJK with kana, Thai, Lao, Khmer, Myanmar, Hangul), so a
//      leading space or Latin letter never glues onto them, and a Thai run
//      ends where a CJK one starts;
//   3. main regex:  [ascii-punct][A-Za-z]+
//                 | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//                 |  ?[\p{P}\p{S}]+[\r\n]*
//                 | \s*[\r\n]+ | \s+(?!\S) | \s+
// \p{P}\p{S} is read from the generated table, so a format character
// (U+FEFF, U+00AD, ZWNJ), which is neither, may lead a letter run. Text no
// alternative matches (a run of U+200B, of control characters) is one piece,
// as tokenizers' Isolated split keeps each gap between matches whole. The
// script groups are the publisher's (arcee-ai/Trinity-Nano-Preview
// tokenizer.json), Thai as the whole block U+0E00..U+0E7F.
// The script group a code point's run belongs to, or 0
static int afmoe_script(uint32_t c) {
    if ((c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3040 && c <= 0x309F) ||
        (c >= 0x30A0 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) ||
        (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFF65 && c <= 0xFF9F) ||
        (c >= 0x2F00 && c <= 0x2FDF)) return 1;          // CJK, kana, Kangxi
    if (c >= 0x0E00 && c <= 0x0E7F) return 2;            // Thai
    if (c >= 0x0E80 && c <= 0x0EFF) return 3;            // Lao
    if (c >= 0x1780 && c <= 0x17FF) return 4;            // Khmer
    if ((c >= 0x1000 && c <= 0x109F) || (c >= 0xAA60 && c <= 0xAA7F) ||
        (c >= 0xA9E0 && c <= 0xA9FF)) return 5;          // Myanmar
    if ((c >= 0xAC00 && c <= 0xD7AF) || (c >= 0x1100 && c <= 0x11FF)) return 6;   // Hangul
    return 0;
}
static bool cp_afmoe_cjk(uint32_t c) { return afmoe_script(c) != 0; }
static bool cp_ascii_punct(uint32_t c) {
    return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') ||
           (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
}
// One alternative of the passes at i: the end of its match, or i
static int afmoe_match(const uint32_t *cp, int i, int ncp) {
    // Digits(individual_digits=false) isolates a run of \p{N}; the three
    // \p{Nd} splits after it group its decimal digits by three from the
    // right, and the numbers between them (superscripts, fractions) are a
    // piece of their own that no later pass can split: "1²" is 1|².
    if (cp_decimal(cp[i])) {
        int L = 0;
        while (i + L < ncp && cp_decimal(cp[i + L])) L++;
        int first = L % 3;
        return i + (first ? first : 3);
    }
    if (cp_digit(cp[i])) {
        int j = i;
        while (j < ncp && cp_digit(cp[j]) && !cp_decimal(cp[j])) j++;
        return j;
    }
    int g = afmoe_script(cp[i]);
    if (g) {
        int j = i;
        while (j < ncp && afmoe_script(cp[j]) == g) j++;
        return j;
    }
    // [ascii-punct][A-Za-z]+  (leads the alternation, so "'s" stays whole)
    if (cp_ascii_punct(cp[i]) && i + 1 < ncp &&
        ((cp[i + 1] >= 'a' && cp[i + 1] <= 'z') ||
         (cp[i + 1] >= 'A' && cp[i + 1] <= 'Z'))) {
        int j = i + 1;
        while (j < ncp && ((cp[j] >= 'a' && cp[j] <= 'z') ||
                           (cp[j] >= 'A' && cp[j] <= 'Z'))) j++;
        return j;
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+, stopping at a script fragment:
    // with the leading character first, then without it (a mark is both)
    {
        uint32_t c = cp[i];
        bool lead = c != '\r' && c != '\n' && !cp_letter(c) && !cp_punct_sym(c);
        for (int s = lead ? i + 1 : i; s >= i; s--) {
            int j = s;
            while (j < ncp && (cp_letter(cp[j]) || cp_mark(cp[j])) && !cp_afmoe_cjk(cp[j])) j++;
            if (j > s) return j;
        }
    }
    //  ?[\p{P}\p{S}]+[\r\n]*
    {
        int j = (cp[i] == ' ' && i + 1 < ncp && cp_punct_sym(cp[i + 1]))
                ? i + 1 : i;
        if (j < ncp && cp_punct_sym(cp[j])) {
            while (j < ncp && cp_punct_sym(cp[j]) && !cp_afmoe_cjk(cp[j])) j++;
            while (j < ncp && (cp[j] == '\r' || cp[j] == '\n')) j++;
            return j;
        }
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    {
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        // the digit and script passes run BEFORE the main regex in the
        // reference, so a following digit/script char is a fragment boundary
        // there: \s+(?!\S) sees end-of-fragment and keeps every space
        if (j < ncp && j - i > 1 &&
            !cp_digit(cp[j]) && !cp_afmoe_cjk(cp[j])) j--;
        return j;
    }
}

static int afmoe_split_next(const uint32_t *cp, int i, int ncp) {
    int e = afmoe_match(cp, i, ncp);
    if (e > i) return e;
    int j = i + 1;                 // a gap between matches is one piece
    while (j < ncp && afmoe_match(cp, j, ncp) == j) j++;
    return j;
}

// spark2_5, the publisher's tokenizer.json pre_tokenizer in order:
//   Split \p{N}{1,3}; Split [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+;
//   Split [ascii-punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//         |  ?[\p{P}\p{S}]+ | [\r\n] | \s+(?!\S) | \s+;
//   Digits(individual_digits).
// afmoe's main regex except two clauses: a punctuation run takes no trailing
// newlines, and a newline is one character on its own (no \s*[\r\n]+). The
// two digit passes leave every digit alone, and each digit and CJK run is a
// fragment boundary for the whitespace lookahead, as in afmoe.
static bool cp_spark25_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) ||   // CJK Unified, to U+9FA5
           (c >= 0x3040 && c <= 0x309F) ||   // Hiragana
           (c >= 0x30A0 && c <= 0x30FF);     // Katakana
}
static int spark25_match(const uint32_t *cp, int i, int ncp) {
    if (cp_digit(cp[i])) return i + 1;
    if (cp_spark25_cjk(cp[i])) {
        int j = i;
        while (j < ncp && cp_spark25_cjk(cp[j])) j++;
        return j;
    }
    if (cp_ascii_punct(cp[i]) && i + 1 < ncp &&
        ((cp[i + 1] >= 'a' && cp[i + 1] <= 'z') ||
         (cp[i + 1] >= 'A' && cp[i + 1] <= 'Z'))) {
        int j = i + 1;
        while (j < ncp && ((cp[j] >= 'a' && cp[j] <= 'z') ||
                           (cp[j] >= 'A' && cp[j] <= 'Z'))) j++;
        return j;
    }
    {   // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+, stopping at a CJK fragment:
        // with the leading character first, then without it (a mark is both)
        uint32_t c = cp[i];
        bool lead = c != '\r' && c != '\n' && !cp_letter(c) && !cp_punct_sym(c);
        for (int s = lead ? i + 1 : i; s >= i; s--) {
            int j = s;
            while (j < ncp && (cp_letter(cp[j]) || cp_mark(cp[j])) && !cp_spark25_cjk(cp[j])) j++;
            if (j > s) return j;
        }
    }
    {   //  ?[\p{P}\p{S}]+ (no trailing newlines)
        int j = (cp[i] == ' ' && i + 1 < ncp && cp_punct_sym(cp[i + 1]))
                ? i + 1 : i;
        if (j < ncp && cp_punct_sym(cp[j])) {
            while (j < ncp && cp_punct_sym(cp[j]) && !cp_spark25_cjk(cp[j])) j++;
            return j;
        }
    }
    if (cp[i] == '\r' || cp[i] == '\n') return i + 1;   // [\r\n]
    {   // \s+(?!\S) | \s+, the lookahead ending at a fragment boundary
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        if (j < ncp && j - i > 1 &&
            !cp_digit(cp[j]) && !cp_spark25_cjk(cp[j])) j--;
        return j;
    }
}

static int spark25_split_next(const uint32_t *cp, int i, int ncp) {
    int e = spark25_match(cp, i, ncp);
    if (e > i) return e;
    int j = i + 1;                 // a gap between matches is one piece
    while (j < ncp && spark25_match(cp, j, ncp) == j) j++;
    return j;
}

// k2-horizon: the Llama 3 regex whose letter run is (\p{L}|\p{M}|ZWNJ|ZWJ)+.
// The symbol run stays [^\s\p{L}\p{N}]: unlike qwen35's it does NOT exclude
// marks, so a mark after a symbol extends the symbol run.
static bool k2h_letterish(uint32_t c) {
    return cp_letter(c) || cp_mark(c) || c == 0x200C || c == 0x200D;
}
static int k2h_split_next(const uint32_t *cp, int i, int ncp) {
    int adv = contraction_len(cp, i, ncp);
    if (adv) return i + adv;
    // [^\r\n\p{L}\p{N}]? then the letter run
    if (!cp_letter(cp[i]) && !cp_digit(cp[i]) && cp[i] != '\r' && cp[i] != '\n' &&
        i + 1 < ncp && k2h_letterish(cp[i + 1])) {
        int j = i + 1;
        while (j < ncp && k2h_letterish(cp[j])) j++;
        return j;
    }
    if (k2h_letterish(cp[i])) {
        int j = i;
        while (j < ncp && k2h_letterish(cp[j])) j++;
        return j;
    }
    if (cp_digit(cp[i])) {
        int j = i;
        while (j < ncp && cp_digit(cp[j]) && j - i < 3) j++;
        return j;
    }
    {   //  ?[^\s\p{L}\p{N}]+[\r\n]*
        int j = (cp[i] == ' ' && i + 1 < ncp && cp_other(cp[i + 1])) ? i + 1 : i;
        if (j < ncp && cp_other(cp[j])) {
            while (j < ncp && cp_other(cp[j])) j++;
            while (j < ncp && (cp[j] == '\r' || cp[j] == '\n')) j++;
            return j;
        }
    }
    {   // \s*[\r\n]+ | \s+(?!\S) | \s+
        int j = i;
        while (j < ncp && cp_space(cp[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        if (j < ncp && j - i > 1) j--;
        return j > i ? j : i + 1;
    }
}

// smollm runs a Digits(individual_digits) pass before the GPT-2 regex, so every
// digit stands alone and never takes a leading space. Splitting first also
// bounds the regex: in "  12" the space run ends at the digit and stays whole,
// where "  leading" gives a space back to the word.
// flint (RecursiveSI/flint tokenizer.json, llama.cpp pre "flint"): a
// Sequence of three Isolated Splits, folded into one scanner the way afmoe's
// is, because each pass only cuts the fragments the one before it left:
//   1. \p{N}{1,3}, from the left;
//   2. [一-龥぀-ゟ゠-ヿ]+ (CJK unified ideographs to
//      U+9FA5, hiragana, katakana);
//   3. within what is left, the o200k letter alternatives (tekken_letters)
//      with a contraction suffix, then ` ?[\p{P}\p{S}]+[\r\n]*` (no '/' in
//      the tail, unlike o200k), then the three whitespace alternatives.
//      The pass has no digit alternative, and a character none of them
//      matches is a piece of its own up to the next match (Isolated keeps
//      the gaps).
static bool cp_flint_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x309F) ||
           (c >= 0x30A0 && c <= 0x30FF);
}
// one match of pass 3 at i within [i, end), or i when nothing matches there
static int flint_pass3(const uint32_t *cp, int i, int end) {
    int adv = tekken_letters(cp, i, end);
    if (adv > i) return adv + contraction_len(cp, adv, end);
    {   // ` ?[\p{P}\p{S}]+[\r\n]*`
        int j = (cp[i] == ' ' && i + 1 < end && cp_punct_sym(cp[i + 1])) ? i + 1 : i;
        if (j < end && cp_punct_sym(cp[j])) {
            while (j < end && cp_punct_sym(cp[j])) j++;
            while (j < end && (cp[j] == '\r' || cp[j] == '\n')) j++;
            return j;
        }
    }
    if (cp_space(cp[i])) {   // \s*[\r\n]+ | \s+(?!\S) | \s+
        int j = i;
        while (j < end && cp_space(cp[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++)
            if (cp[k] == '\r' || cp[k] == '\n') last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        if (j < end && j - i > 1) j--;
        return j;
    }
    return i;
}
static int flint_split_next(const uint32_t *cp, int i, int ncp) {
    if (cp_digit(cp[i])) {
        int j = i;
        while (j < ncp && cp_digit(cp[j]) && j - i < 3) j++;
        return j;
    }
    if (cp_flint_cjk(cp[i])) {
        int j = i;
        while (j < ncp && cp_flint_cjk(cp[j])) j++;
        return j;
    }
    int end = i;   // the fragment passes 1 and 2 left
    while (end < ncp && !cp_digit(cp[end]) && !cp_flint_cjk(cp[end])) end++;
    int m = flint_pass3(cp, i, end);
    if (m > i) return m;
    int j = i + 1;   // an unmatched run up to the next match
    while (j < end && flint_pass3(cp, j, end) == j) j++;
    return j;
}

// deepseek-llm (DeepSeek LLM, V2 and V3's tokenizer.json): a Sequence of
// isolated Splits, each applied to the previous one's pieces, then Digits
// (individual) and ByteLevel without the GPT-2 regex:
//   1. [\r\n]
//   2. \s?[DS_L]+   (the 87 ranges below: Latin, Greek, Cyrillic, ... letters)
//   3. \s?[!-/:-~ U+FF01-FF0F U+FF1A-FF5E U+2018-201F U+3000-3002]+
//   4. \s+$          (the end is the end of the level-3 piece)
//   5. [U+4E00-9FA5 U+0800-4E00 U+AC00-D7FF]+
//   6. each \p{N} alone
// Every final boundary is a boundary of each level's own scan restarted
// there (a level only refines the one above it, and each regex scans left to
// right from its piece start), so the piece starting at i is found by
// walking the levels down from i. Level 3's [:-~] holds the ASCII letters, so
// it splits a level-2 run such as " \u00e9a" into " \u00e9" and "a", as the
// publisher's tokenizer does.
static const uint32_t ds_letters[][2] = {
    {0x0041, 0x005A}, {0x0061, 0x007A}, {0x00B5, 0x00B5}, {0x00C0, 0x00D6}, {0x00D8, 0x00F6}, {0x00F8, 0x01BA},
    {0x01BC, 0x01BF}, {0x01C4, 0x0293}, {0x0295, 0x02AF}, {0x0370, 0x0373}, {0x0376, 0x0376}, {0x0377, 0x0377},
    {0x037B, 0x037D}, {0x037F, 0x037F}, {0x0386, 0x0386}, {0x0388, 0x038A}, {0x038C, 0x038C}, {0x038E, 0x03A1},
    {0x03A3, 0x03F5}, {0x03F7, 0x0481}, {0x048A, 0x052F}, {0x0531, 0x0556}, {0x10A0, 0x10C5}, {0x13A0, 0x13F5},
    {0x13F8, 0x13FD}, {0x1C90, 0x1CBA}, {0x1CBD, 0x1CBF}, {0x1D00, 0x1D2B}, {0x1D6B, 0x1D77}, {0x1D79, 0x1D9A},
    {0x1E00, 0x1F15}, {0x1F18, 0x1F1D}, {0x1F20, 0x1F45}, {0x1F48, 0x1F4D}, {0x1F50, 0x1F57}, {0x1F59, 0x1F59},
    {0x1F5B, 0x1F5B}, {0x1F5D, 0x1F5D}, {0x1F5F, 0x1F7D}, {0x1F80, 0x1FB4}, {0x1FB6, 0x1FBC}, {0x1FBE, 0x1FBE},
    {0x1FC2, 0x1FC4}, {0x1FC6, 0x1FCC}, {0x1FD0, 0x1FD3}, {0x1FD6, 0x1FDB}, {0x1FE0, 0x1FEC}, {0x1FF2, 0x1FF4},
    {0x1FF6, 0x1FFC}, {0x2102, 0x2102}, {0x2107, 0x2107}, {0x210A, 0x2113}, {0x2115, 0x2115}, {0x2119, 0x211D},
    {0x2124, 0x2124}, {0x2126, 0x2126}, {0x2128, 0x2128}, {0x212A, 0x212D}, {0x212F, 0x2134}, {0x2139, 0x2139},
    {0x213C, 0x213F}, {0x2145, 0x2149}, {0x214E, 0x214E}, {0x2183, 0x2183}, {0x2184, 0x2184}, {0x2C00, 0x2C7B},
    {0x2C7E, 0x2CE4}, {0x2CEB, 0x2CEE}, {0x2CF2, 0x2CF2}, {0x2CF3, 0x2CF3}, {0xA640, 0xA66D}, {0xA680, 0xA69B},
    {0xA722, 0xA76F}, {0xA771, 0xA787}, {0xA78B, 0xA78E}, {0xAB70, 0xABBF}, {0xFB00, 0xFB06}, {0xFB13, 0xFB17},
    {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0x10400, 0x1044F}, {0x104B0, 0x104D3}, {0x104D8, 0x104FB}, {0x10C80, 0x10CB2},
    {0x10CC0, 0x10CF2}, {0x118A0, 0x118DF}, {0x1E900, 0x1E943},
};
static bool cp_ds_letter(uint32_t c) {
    int lo = 0, hi = (int)(sizeof ds_letters / sizeof ds_letters[0]) - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (c < ds_letters[mid][0]) hi = mid - 1;
        else if (c > ds_letters[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}
static bool cp_ds_punct(uint32_t c) {
    return (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x7E) ||
           (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF5E) ||
           (c >= 0x2018 && c <= 0x201F) || (c >= 0x3000 && c <= 0x3002);
}
static bool cp_ds_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x0800 && c <= 0x4E00) ||
           (c >= 0xAC00 && c <= 0xD7FF);
}
static bool cp_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
// level 2 of deepseek_llm_split_next: \s?L+ starting at j (no level-1 break
// inside the piece)
static inline bool ds_l2_at(const uint32_t *cp, int j, int end) {
    return cp_ds_letter(cp[j]) ||
           (cp_space(cp[j]) && !cp_crlf(cp[j]) && j + 1 < end && cp_ds_letter(cp[j + 1]));
}

static int deepseek_llm_split_next(const uint32_t *cp, int i, int ncp) {
    if (cp_crlf(cp[i])) return i + 1;                                  // level 1
    int e2;
    if (ds_l2_at(cp, i, ncp)) {
        e2 = cp_ds_letter(cp[i]) ? i + 1 : i + 2;
        while (e2 < ncp && cp_ds_letter(cp[e2])) e2++;
    } else {
        e2 = i + 1;
        while (e2 < ncp && !cp_crlf(cp[e2]) && !ds_l2_at(cp, e2, ncp)) e2++;
    }
    // level 3 within [i, e2): \s?P+, the optional space greedy
    int e3;
    bool sp_p = cp_space(cp[i]) && i + 1 < e2 && cp_ds_punct(cp[i + 1]);
    if (sp_p || cp_ds_punct(cp[i])) {
        e3 = sp_p ? i + 2 : i + 1;
        while (e3 < e2 && cp_ds_punct(cp[e3])) e3++;
    } else {
        e3 = i + 1;
        while (e3 < e2 && !cp_ds_punct(cp[e3]) &&
               !(cp_space(cp[e3]) && e3 + 1 < e2 && cp_ds_punct(cp[e3 + 1]))) e3++;
    }
    // level 4 within [i, e3): the trailing whitespace run
    int t = e3;
    while (t > i && cp_space(cp[t - 1])) t--;
    int e4 = (t == i || t == e3) ? e3 : t;
    // level 5 within [i, e4): CJK runs
    int e5 = i + 1;
    if (cp_ds_cjk(cp[i])) { while (e5 < e4 && cp_ds_cjk(cp[e5])) e5++; }
    else while (e5 < e4 && !cp_ds_cjk(cp[e5])) e5++;
    // level 6 within [i, e5): every digit alone
    if (cp_digit(cp[i])) return i + 1;
    int e6 = i + 1;
    while (e6 < e5 && !cp_digit(cp[e6])) e6++;
    return e6;
}

static int smollm_split_next(const uint32_t *cp, int i, int ncp) {
    if (cp_digit(cp[i])) return i + 1;
    int seg = i;
    while (seg < ncp && !cp_digit(cp[seg])) seg++;
    return gpt2_split_next(cp, i, seg);
}

// The rank of the merge "left right", or -1. A key past the stack buffer
// is built on the heap: until 2026-10-30 such keys were skipped, so no
// token longer than about 255 bytes in byte-level form was ever built
// (MiniCPM5's run of 160 spaces came out as two 128-space tokens).
static int bpe_merge_rank(tokenizer *t, const char *w, int a, int al, int b, int bl) {
    char stack[512];
    size_t kl = (size_t)al + 1 + (size_t)bl;
    char *key = kl <= sizeof stack ? stack : malloc(kl);
    if (!key) { tls_encode_oom = true; return -1; }
    memcpy(key, w + a, (size_t)al);
    key[al] = ' ';
    memcpy(key + al + 1, w + b, (size_t)bl);
    int rank = hmap_get(&t->merges, key, kl);
    if (key != stack) free(key);
    return rank;
}

// BPE merge within one pre-token (already byte->unicode mapped, utf8 string)
// Same candidate rule as the SentencePiece side, keyed on merge rank.
static bool bpe_push_pair(tokenizer *t, const char *w, const int *st,
                          const int *ln, const int *next, mheap *h, int l) {
    if (l < 0) return true;
    int r = next[l];
    if (r < 0) return true;
    int rank = bpe_merge_rank(t, w, st[l], ln[l], st[r], ln[r]);
    if (rank < 0) return true;
    mcand c = { (float)rank, l, r, ln[l], ln[r] };
    return mh_push(h, c);
}

static int bpe_word(tokenizer *t, const char *w, int n, int32_t *out, int cap, int n_out) {
    if (n <= 0) return n_out;
    if (t->ignore_merges) {
        // the publisher's model vocabulary only: a control or added token's
        // text is matched before the split, never as a pre-token
        int id = hmap_get(&t->vocab, w, (size_t)n);
        if (id >= 0 && (!t->ttype || t->ttype[id] == TT_NORMAL)) {
            if (n_out < cap) out[n_out++] = id;
            return n_out;
        }
    }
    size_t max_sym = (size_t)n + 1;
    // one block, four slices: the linked list needs two arrays the compacting
    // version did not, and four separate mallocs per pre-token showed up
    int *mem = malloc(sizeof(int) * max_sym * 4);
    if (!mem) { tls_encode_oom = true; return n_out; }
    int *st = mem, *ln = mem + max_sym, *next = mem + 2 * max_sym,
        *prev = mem + 3 * max_sym;
    int ns = 0;
    for (int i = 0; i < n; ) {
        int l = u8_len((uint8_t)w[i]);
        if (i + l > n) l = 1;
        st[ns] = i; ln[ns] = l;
        prev[ns] = ns - 1; next[ns] = ns + 1;
        ns++;
        i += l;
    }
    if (ns > 0) next[ns - 1] = -1;
    // A linked list rather than a compacted array: the queue holds indices, so
    // they have to stay put. Order along the list is still left to right, which
    // is what makes "smaller index" the same tie-break the old scan had.
    if (!use_merge_queue(ns)) {
        while (ns > 1) {
            int best_rank = INT_MAX, best = -1;
            for (int i = 0; i != -1 && next[i] != -1; i = next[i]) {
                int j = next[i];
                int r = bpe_merge_rank(t, w, st[i], ln[i], st[j], ln[j]);
                if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
            }
            if (best < 0) break;
            int j = next[best];
            ln[best] += ln[j];
            next[best] = next[j];
            if (next[j] != -1) prev[next[j]] = best;
            ns--;
        }
    } else {
        mheap h;
        mh_init(&h);
        bool oom = false;
        for (int i = 0; i != -1 && next[i] != -1; i = next[i])
            if (!bpe_push_pair(t, w, st, ln, next, &h, i)) { oom = true; break; }
        mcand c;
        while (!oom && mh_pop(&h, &c)) {
            if (!MC_LIVE(c, ln, next)) continue;
            int j = next[c.l];
            ln[c.l] += ln[j];
            next[c.l] = next[j];
            if (next[j] != -1) prev[next[j]] = c.l;
            ln[j] = 0;                    // absorbed: fails MC_LIVE from here on
            if (!bpe_push_pair(t, w, st, ln, next, &h, prev[c.l]) ||
                !bpe_push_pair(t, w, st, ln, next, &h, c.l)) { oom = true; break; }
        }
        mh_free(&h);
        if (oom) { free(mem); tls_encode_oom = true; return n_out; }
    }
    for (int i = 0; i != -1; i = next[i]) {
        int id = hmap_get(&t->vocab, w + st[i], ln[i]);
        if (id < 0) {
            // fall back to per-character lookup, then to the <0xNN> byte
            // pieces. Silently dropping a character loses input outright:
            // gemma4's vocabulary has no literal CR or U+00A0 piece, and both
            // must decompose to their UTF-8 bytes the way the reference does.
            // A gpt2-style BPE vocabulary carries no <0xNN> pieces and its
            // byte->unicode alphabet already covers every byte, so this path
            // stays unreachable there.
            for (int j = 0; j < ln[i]; ) {
                int l = u8_len((uint8_t)w[st[i] + j]);
                if (j + l > ln[i]) l = ln[i] - j;   /* a lead byte cut by the segment end */
                int cid = hmap_get(&t->vocab, w + st[i] + j, l);
                if (cid >= 0) {
                    if (n_out < cap) out[n_out++] = cid;
                } else {
                    for (int b = 0; b < l; b++) {
                        char name[8];
                        snprintf(name, sizeof(name), "<0x%02X>",
                                 (uint8_t)w[st[i] + j + b]);
                        int bid = hmap_get(&t->vocab, name, 6);
                        if (bid < 0) bid = t->unk_id;
                        if (bid >= 0 && n_out < cap) out[n_out++] = bid;
                    }
                }
                j += l;
            }
        } else if (n_out < cap) {
            out[n_out++] = id;
        }
    }
    free(mem);
    return n_out;
}

static int bpe_encode_split(tokenizer *t, const char *text, size_t n,
                            int32_t *out, int cap, int n_out) {
    if (n == 0) return n_out;
    if (n > SIZE_MAX / sizeof(size_t) - 2 || n > (SIZE_MAX - 8) / 2) return n_out;
    // decode to codepoints, remembering byte offsets
    uint32_t *cp = malloc(sizeof(uint32_t) * (n + 1));
    size_t *off = malloc(sizeof(size_t) * (n + 2));
    // byte->unicode expands ascii <0x80 to <=2 bytes
    char *word = malloc(n * 2 + 8);
    if (!cp || !off || !word) { free(cp); free(off); free(word); tls_encode_oom = true; return n_out; }
    int ncp = 0;
    for (size_t i = 0; i < n; ) {
        int l = u8_len((uint8_t)text[i]);
        if (i + l > n) l = 1;
        off[ncp] = i;
        cp[ncp++] = u8_decode(text + i, l);
        i += l;
    }
    off[ncp] = n;

    // The split rules come from tokenizer.ggml.pre; anything unrecognised keeps
    // the original GPT-2 regex it has always used.
    int max_digits = (t->pre == TOK_PRE_LLAMA3 || t->pre == TOK_PRE_MINICPM5) ? 3
                   : (t->pre == TOK_PRE_QWEN2 || t->pre == TOK_PRE_QWEN35) ? 1 : 0;
    bool marks_join = t->pre == TOK_PRE_QWEN35;
    bool digit_ends = t->pre == TOK_PRE_MINICPM5;
    for (int i = 0; i < ncp; ) {
        int end = t->pre == TOK_PRE_TEKKEN    ? tekken_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_TEKKEN_NUM3 ? tekken_num3_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_KIMI_K2   ? kimi_k2_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_LLAMA4    ? llama4_split_next(cp, i, ncp)
                : max_digits                  ? pre_split_next(cp, i, ncp, max_digits, marks_join, digit_ends)
                : t->pre == TOK_PRE_SMOLLM    ? smollm_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_AFMOE     ? afmoe_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_SPARK25   ? spark25_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_K2H       ? k2h_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_FLINT     ? flint_split_next(cp, i, ncp)
                : t->pre == TOK_PRE_DEEPSEEK_LLM ? deepseek_llm_split_next(cp, i, ncp)
                                              : gpt2_split_next(cp, i, ncp);
        if (end <= i) end = i + 1; // never stall
        // map the original bytes of this pre-token through byte->unicode
        size_t b0 = off[i], b1 = off[end];
        int wl = 0;
        for (size_t b = b0; b < b1; b++)
            wl += u8_encode((uint32_t)t->b2u[(uint8_t)text[b]], word + wl);
        n_out = bpe_word(t, word, wl, out, cap, n_out);
        i = end;
    }
    free(cp); free(off); free(word);
    return n_out;
}

// One run of text between special tokens: the normalizer the publisher
// declares (NFC for Qwen), then the split and the merges.
static int bpe_encode_text(tokenizer *t, const char *text, size_t n,
                           int32_t *out, int cap, int n_out) {
    char *norm = NULL;
    size_t nn = 0;
    bool oom = false;
    if (t->nfc && nfc_utf8(text, n, &norm, &nn, &oom)) {
        int r = bpe_encode_split(t, norm, nn, out, cap, n_out);
        free(norm);
        return r;
    }
    if (oom) { tls_encode_oom = true; return n_out; }
    return bpe_encode_split(t, text, n, out, cap, n_out);
}

// gemma4: SPM-style BPE — the normalizer replaces spaces with U+2581 and BPE
// merges run over raw UTF-8 with no byte-encoding; only newline runs split
// pre-tokens (merge keys never contain newlines)
static int bpe_spm_encode_text(tokenizer *t, const char *text, size_t n,
                               int32_t *out, int cap, int n_out) {
    if (n == 0) return n_out;
    if (n > (SIZE_MAX - 4) / 3) { tls_encode_oom = true; return n_out; }
    char *buf = malloc(n * 3 + 4);
    if (!buf) { tls_encode_oom = true; return n_out; }
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (text[i] == ' ') { memcpy(buf + m, "\xE2\x96\x81", 3); m += 3; }
        else buf[m++] = text[i];
    }
    size_t i = 0;
    while (i < m) {
        bool nl = buf[i] == '\n';
        size_t j = i;
        while (j < m && (buf[j] == '\n') == nl) j++;
        n_out = bpe_word(t, buf + i, (int)(j - i), out, cap, n_out);
        i = j;
    }
    free(buf);
    return n_out;
}

// ---------------------------------------------------------------- public api

// The encoder proper. `raw_run`, when given, holds for every byte the length
// of the template-owned run starting there (0 for caller text), and a
// special token is recognized only when it lies entirely inside such a run.
// `brk`, when given, marks the bytes a new segment starts at: the text before
// is tokenized apart from the text after, as an encoder that tokenizes its
// segments one by one does (literal_controls: Qwen4's).
static int encode_core_b(tokenizer *t, const char *text, size_t n,
                         const size_t *raw_run, const unsigned char *brk,
                         int32_t *out, int cap, bool add_bos, bool parse_special);
static int encode_core(tokenizer *t, const char *text, size_t n,
                       const size_t *raw_run, int32_t *out, int cap,
                       bool add_bos, bool parse_special) {
    return encode_core_b(t, text, n, raw_run, NULL, out, cap, add_bos, parse_special);
}

static int encode_core_b(tokenizer *t, const char *text, size_t n,
                         const size_t *raw_run, const unsigned char *brk,
                         int32_t *out, int cap, bool add_bos, bool parse_special) {
    int n_out = 0;
    tls_encode_oom = false;   // set by a helper that had to drop a segment
    // A render whose template writes the BOS itself (R4.50.10: OLMo 2 Instruct's, the one template that sets
    // bos_in_template) is not given a second one. Only in prompt mode (raw_run given), and only when the render's
    // first template-owned run spells the BOS control token. Raw prompts and caller text never take this path, nor
    // any tokenizer bound to another template, so the BOS of every other family is as before.
    if (raw_run && parse_special && t->bos_in_template && t->bos_id >= 0 && tok_is_control(t, t->bos_id)) {
        const gg_str *bt = &t->tokens[t->bos_id];
        if (bt->n > 0 && bt->n <= n && raw_run[0] >= bt->n && memcmp(text, bt->s, bt->n) == 0) add_bos = false;
    }
    if (add_bos && t->add_bos && t->bos_id >= 0 && n_out < cap)
        out[n_out++] = t->bos_id;

    size_t seg = 0;   // start of pending plain-text segment
    bool first = true;
    for (size_t i = 0; i < n; ) {
        if (brk && brk[i] && i > seg) {
            // a segment boundary: the pending text is tokenized on its own
            n_out = t->model == TOK_SPM
                ? spm_encode_text(t, text + seg, i - seg, out, cap, n_out, first)
                : t->model == TOK_BPE_SPM
                ? bpe_spm_encode_text(t, text + seg, i - seg, out, cap, n_out)
                : bpe_encode_text(t, text + seg, i - seg, out, cap, n_out);
            seg = i;
            first = false;
        }
        int matched = -1;
        if (parse_special && (!raw_run || raw_run[i] > 0)) {
            int b0 = (uint8_t)text[i];
            for (int s = t->sb_off[b0]; s < t->sb_off[b0 + 1]; s++) {
                gg_str *tok = &t->tokens[t->special_ids[s]];
                if (tok->n <= n - i && memcmp(text + i, tok->s, tok->n) == 0 &&
                    (!raw_run || tok->n <= raw_run[i])) {
                    matched = t->special_ids[s];
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (i > seg) {
                n_out = t->model == TOK_SPM
                    ? spm_encode_text(t, text + seg, i - seg, out, cap, n_out, first)
                    : t->model == TOK_BPE_SPM
                    ? bpe_spm_encode_text(t, text + seg, i - seg, out, cap, n_out)
                    : bpe_encode_text(t, text + seg, i - seg, out, cap, n_out);
            }
            if (n_out < cap) out[n_out++] = matched;
            i += t->tokens[matched].n;
            seg = i;
            first = false;
        } else {
            i++;
        }
    }
    if (n > seg) {
        n_out = t->model == TOK_SPM
            ? spm_encode_text(t, text + seg, n - seg, out, cap, n_out, first)
            : t->model == TOK_BPE_SPM
            ? bpe_spm_encode_text(t, text + seg, n - seg, out, cap, n_out)
            : bpe_encode_text(t, text + seg, n - seg, out, cap, n_out);
    }
    // A dropped segment would look like a legitimately shorter prompt; refuse
    // to return a silently truncated tokenization.
    if (tls_encode_oom) return -1;
    return n_out;
}

int tok_encode(tokenizer *t, const char *text, int32_t *out, int cap,
               bool add_bos, bool parse_special) {
    return encode_core(t, text, strlen(text), NULL, out, cap, add_bos, parse_special);
}

int tok_encode_n(tokenizer *t, const char *text, size_t n, int32_t *out, int cap,
                 bool add_bos, bool parse_special) {
    return encode_core(t, text, n, NULL, out, cap, add_bos, parse_special);
}

size_t tok_strip_marks(char *s) {
    size_t w = 0;
    for (size_t r = 0; s[r]; r++)
        if (s[r] != PROMPT_RAW_OPEN && s[r] != PROMPT_RAW_CLOSE) s[w++] = s[r];
    s[w] = 0;
    return w;
}

// A rendered prompt: the marks are lifted out, the text between them is
// tokenized as one contiguous piece (so every merge sees exactly the bytes
// the model would see), and a special token is recognized only inside a
// template-owned run. Text with no marks at all is entirely caller text.
int tok_encode_prompt(tokenizer *t, const char *text, int32_t *out, int cap,
                      bool add_bos) {
    size_t n = strlen(text);
    char *clean = malloc(n + 1);
    unsigned char *own = malloc(n + 1);
    size_t *run = malloc(sizeof(size_t) * (n + 1));
    if (!clean || !own || !run) {
        free(clean); free(own); free(run);
        tls_encode_oom = true;
        return -1;
    }
    // literal_controls (Qwen4): every mark starts a segment, tokenized on its own
    unsigned char *brk = t->literal_controls ? calloc(n + 1, 1) : NULL;
    if (t->literal_controls && !brk) {
        free(clean); free(own); free(run);
        tls_encode_oom = true;
        return -1;
    }
    size_t m = 0;
    bool raw = false;
    for (size_t i = 0; i < n; i++) {
        if (text[i] == PROMPT_RAW_OPEN) { raw = true; if (brk) brk[m] = 1; continue; }
        if (text[i] == PROMPT_RAW_CLOSE) { raw = false; if (brk) brk[m] = 1; continue; }
        own[m] = raw;
        clean[m++] = text[i];
    }
    clean[m] = 0;
    size_t acc = 0;   // run[i]: template-owned bytes from i onward, 0 for text
    for (size_t i = m; i-- > 0; ) {
        acc = own[i] ? acc + 1 : 0;
        run[i] = acc;
    }
    int r = encode_core_b(t, clean, m, run, brk, out, cap, add_bos, true);
    free(clean); free(own); free(run); free(brk);
    return r;
}

int tok_encode_fit(tokenizer *t, const char *text, bool add_bos, tok_mode mode,
                   int spare, int32_t **out) {
    *out = NULL;
    size_t n = strlen(text);
    if (spare < 0) spare = 0;
    if (n > (size_t)INT_MAX / 4) return -1;
    int cap = (int)(n + 16 + (size_t)spare);
    for (;;) {
        int32_t *buf = malloc(sizeof(int32_t) * (size_t)cap);
        if (!buf) return -1;
        int k = mode == TOK_PROMPT ? tok_encode_prompt(t, text, buf, cap, add_bos)
              : tok_encode(t, text, buf, cap, add_bos, mode == TOK_RAW && !t->literal_controls);
        if (k < 0) { free(buf); return -1; }
        // fits with the spare slots free: the encoder did not stop short
        if (k + spare < cap) { *out = buf; return k; }
        free(buf);
        if (cap > INT_MAX / 2) return -1;
        cap *= 2;
    }
}

bool tok_is_control(tokenizer *t, int id) {
    if (id < 0 || id >= t->n_vocab) return false;
    int tt = t->ttype ? t->ttype[id] : TT_NORMAL;
    return tt == TT_CONTROL;
}

bool tok_is_special(tokenizer *t, int id) {
    if (id < 0 || id >= t->n_vocab) return false;
    int tt = t->ttype ? t->ttype[id] : TT_NORMAL;
    return tt == TT_CONTROL || tt == TT_USER_DEFINED;
}

const char *tok_raw(tokenizer *t, int id) {
    if (id < 0 || id >= t->n_vocab) return NULL;
    return t->tokens[id].s;
}

static void stop_add_id(int *out, int *n, int cap, int id) {
    if (id < 0 || *n >= cap) return;
    for (int j = 0; j < *n; j++) if (out[j] == id) return;
    out[(*n)++] = id;
}

// Admit one stop token by its vocabulary spelling. Silent on a token this
// model does not have, on a duplicate, and on a full list — each is a reason
// this spelling contributes nothing, not a reason to fail an engine. A match
// counts only when it is a control or user-defined token: Qwen3's and Gemma
// 4's vocabularies also hold "</s>" as an ordinary token (ids 128247 and
// 212), which their tokenizers never produce from text ("</s>" encodes as
// "</" "s" ">"); a model that samples one is writing text, not ending its
// turn. A file without token types cannot tell, so its matches stay stops.
static void stop_add(tokenizer *t, int *out, int *n, int cap, const char *spelling) {
    int id = tok_find(t, spelling);
    if (id < 0 || (t->ttype && !tok_is_special(t, id))) return;
    stop_add_id(out, n, cap, id);
}

int tok_stop_ids(tokenizer *t, const char *arch, int *out, int cap) {
    int n = 0;
    stop_add_id(out, &n, cap, t->eos_id);
    static const char *stops[] = { "<|im_end|>", "<|eot_id|>", "<|end_of_text|>",
                                   "<|endoftext|>", "</s>",
                                   // gemma turn terminators (gemma1-3 / gemma4)
                                   "<end_of_turn>", "<turn|>",
                                   // gemma4 ends a turn of tool calls with
                                   // <|tool_response>: google/gemma-4-*'s
                                   // generation_config lists it (id 50) as
                                   // eos beside <turn|> (106) and <eos> (1)
                                   "<|tool_response>",
                                   // phi3 ends assistant turns with <|end|>,
                                   // which is not its declared eos_token_id
                                   "<|end|>",
                                   // muse-glimmer ends turns with <|eot|>,
                                   // also not its declared eos (<|eom|> is
                                   // NOT a stop: it separates a reasoning
                                   // turn from the answer that follows it)
                                   "<|eot|>",
                                   // Nemotron Nano closes every assistant
                                   // turn with <SPECIAL_12>; its declared
                                   // eos is a different token
                                   "<SPECIAL_12>",
                                   // K2-Horizon ends its turns with
                                   // <|ifm|im_end|>; its declared eos is
                                   // <|ifm|endoftext|> (the publisher's
                                   // generation_config lists both)
                                   "<|ifm|im_end|>",
                                   // Kimi-K3 XTML closes every turn with <|end_of_msg|>
                                   "<|end_of_msg|>" };
    _Static_assert(sizeof(stops) / sizeof(*stops) == TOK_STOP_SPELLINGS,
                   "TOK_STOP_SPELLINGS counts the spelling list");
    // gpt-oss / Harmony inverts one of these. <|end|> terminates a NON-final
    // Harmony message — the assistant writes its analysis, closes it with
    // <|end|>, then opens the final channel — so treating <|end|> as a stop
    // ends generation on the reasoning and never reaches the answer. It is in
    // the list above for phi3, whose assistant turns really do end there.
    // <|return|> is Harmony's own end-of-generation marker and takes its place;
    // <|call|> joins it so an unrendered tool attempt stops instead of running
    // away (Harmony tool calling is deliberately not rendered — see template.c).
    const arch_id id = arch_find(arch)->id;
    bool harmony = id == ARCH_GPT_OSS;
    // The file's own end-of-generation ids, whatever their type: a declared
    // id is the publisher's statement. Harmony's <|end|> stays out here too.
    for (int i = 0; i < t->n_eog; i++) {
        const char *s = tok_raw(t, t->eog_ids[i]);
        if (harmony && s && !strcmp(s, "<|end|>")) continue;
        stop_add_id(out, &n, cap, t->eog_ids[i]);
    }
    // Inkling's end_message separates channels; endoftext is padding, not
    // its end of sampling. Keep only the file's declared EOS/EOG ids.
    if (arch && (!strcmp(arch, "inkling2_loop") || !strcmp(arch, "inkling2"))) return n;
    for (size_t i = 0; i < sizeof(stops) / sizeof(*stops); i++) {
        if (harmony && !strcmp(stops[i], "<|end|>")) continue;
        stop_add(t, out, &n, cap, stops[i]);
    }
    if (harmony) {
        static const char *hstops[] = { "<|return|>", "<|call|>" };
        _Static_assert(sizeof(hstops) / sizeof(*hstops) <= TOK_STOP_ARCH_MAX,
                       "TOK_STOP_ARCH_MAX bounds every per-architecture list");
        for (size_t i = 0; i < sizeof(hstops) / sizeof(*hstops); i++)
            stop_add(t, out, &n, cap, hstops[i]);
    }
    // flint ends a turn by starting the next one: its file lists <|user|>,
    // <|observation|> and <|developer|> beside <|end_of_text|> as
    // end-of-generation tokens (tokenizer.ggml.eog_token_ids, read above;
    // llama.cpp's vocab adds the first two by name for this pre). Named here
    // too, so a flint file without that key still stops there.
    if (id == ARCH_FLINT) {
        static const char *fstops[] = { "<|user|>", "<|observation|>", "<|developer|>" };
        _Static_assert(sizeof(fstops) / sizeof(*fstops) <= TOK_STOP_ARCH_MAX,
                       "TOK_STOP_ARCH_MAX bounds every per-architecture list");
        for (size_t i = 0; i < sizeof(fstops) / sizeof(*fstops); i++)
            stop_add(t, out, &n, cap, fstops[i]);
    }
    // apertus ends a turn at the token that closes a tool call as well:
    // swiss-ai's generation_config lists eos [2, 68, 72], 72 being
    // <|tools_suffix|>, and the files declare only 68 (<|assistant_end|>).
    // Without it a reply that wrote a call ran on and invented the result.
    if (id == ARCH_APERTUS) stop_add(t, out, &n, cap, "<|tools_suffix|>");
    return n;
}

int tok_find(tokenizer *t, const char *s) {
    return hmap_get(&t->vocab, s, strlen(s));
}

// Encode raw bytes verbatim: no BOS, no specials, and — the point — none of
// tok_encode's segment-start normalization (SPM's leading-space prefix) nor
// the NFC normalizer, so the token list round-trips to exactly the input
// bytes wherever the vocab can express them. Grammar fast-forward drafts
// through this; a vocab that cannot round-trip some byte simply yields a
// shorter (or empty) draft.
int tok_encode_raw(tokenizer *t, const char *text, int n,
                   int32_t *out, int cap) {
    tls_encode_oom = false;
    if (n <= 0) return 0;
    int k = t->model == TOK_SPM
        ? spm_encode_text(t, text, n, out, cap, 0, false)
        : t->model == TOK_BPE_SPM
        ? bpe_spm_encode_text(t, text, n, out, cap, 0)
        : bpe_encode_split(t, text, n, out, cap, 0);
    return tls_encode_oom ? -1 : k;
}

int tok_decode(tokenizer *t, int id, char *buf, int cap) {
    if (id < 0 || id >= t->n_vocab) return 0;
    int tt = t->ttype ? t->ttype[id] : TT_NORMAL;
    if (tt == TT_CONTROL || tt == TT_UNUSED) return 0;
    gg_str *tok = &t->tokens[id];

    if (t->model == TOK_SPM || t->model == TOK_BPE_SPM) {
        if (tt == TT_BYTE) {
            // "<0xXX>"
            if (tok->n == 6 && cap >= 1) {
                buf[0] = (char)strtol(tok->s + 3, NULL, 16);
                return 1;
            }
            return 0;
        }
        int m = 0;
        for (size_t i = 0; i < tok->n && m < cap - 3; ) {
            if (i + 3 <= tok->n && memcmp(tok->s + i, "\xE2\x96\x81", 3) == 0) {
                buf[m++] = ' ';
                i += 3;
            } else {
                buf[m++] = tok->s[i++];
            }
        }
        return m;
    }

    // BPE: map codepoints back to bytes
    int m = 0;
    for (size_t i = 0; i < tok->n && m < cap; ) {
        int l = u8_len((uint8_t)tok->s[i]);
        if (i + l > tok->n) l = 1;
        uint32_t c = u8_decode(tok->s + i, l);
        if (c < 512 && t->u2b[c] >= 0) buf[m++] = (char)t->u2b[c];
        else {
            // not in byte-alphabet (e.g. user-defined token text): copy as-is
            for (int j = 0; j < l && m < cap; j++) buf[m++] = tok->s[i + j];
        }
        i += l;
    }
    return m;
}
