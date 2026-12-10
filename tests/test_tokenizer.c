// Tokenizer tests against a real SPM (llama) vocabulary.
//
// test.gguf's vocab is byte-fallback only (<unk>, <s>, </s>, <0x00>..<0xFF>),
// so it cannot exercise score-based piece merging at all. These run against
// committed vocabulary-only fixtures carrying the real 32000-piece TinyLlama
// vocab (see scripts/make-vocab-fixture.py). Expected ids are ground truth
// from sentencepiece, not from this implementation, so a wrong-but-
// self-consistent encoder still fails.
//
// Both fixtures must produce identical ids: vocab-spm-zeroscores.gguf carries
// all-zero scores plus a merges list, the shape many real conversions ship,
// and is the regression test for rebuilding scores from merge rank.
#include "runner.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *fixtures[] = {
    "tests/fixtures/vocab-spm.gguf",             // real sentencepiece scores
    "tests/fixtures/vocab-spm-zeroscores.gguf",  // all-zero scores + merges
};

static const char *current; // fixture under test, for failure messages

static void expect_ids(tokenizer *t, const char *text,
                       const int32_t *want, int n_want) {
    int32_t got[64];
    // add_bos and parse_special on: the engine's default path
    int n = tok_encode(t, text, got, (int)(sizeof(got) / sizeof(*got)), true, true);
    if (n != n_want || memcmp(got, want, sizeof(int32_t) * n_want) != 0) {
        fprintf(stderr, "%s: encode(\"%s\"): got [", current, text);
        for (int i = 0; i < n; i++) fprintf(stderr, "%s%d", i ? ", " : "", got[i]);
        fprintf(stderr, "], want [");
        for (int i = 0; i < n_want; i++) fprintf(stderr, "%s%d", i ? ", " : "", want[i]);
        fprintf(stderr, "]\n");
        abort();
    }
}

// Score-based merging: whole word pieces, not per-character fallback, with the
// U+2581 space prefix applied to the first segment.
static void test_spm_merges_whole_words(tokenizer *t) {
    const int32_t want[] = { 1, 15043, 3186 }; // <s> ▁Hello ▁world
    expect_ids(t, "Hello world", want, 3);
}

// Merge order must follow score/rank, not position. Left-to-right merging
// yields ▁llam + a here, which is a valid decoding but the wrong tokenization.
static void test_spm_merge_order_beats_position(tokenizer *t) {
    const int32_t want[] = { 1, 11148, 3304 }; // <s> ▁ll ama
    expect_ids(t, "llama", want, 3);
}

// A codepoint with no vocab piece decomposes to one <0xNN> token per UTF-8
// byte, and merging resumes normally afterwards.
static void test_spm_byte_fallback(tokenizer *t) {
    // <s> ▁ <0xF0> <0x9F> <0xA6> <0x99> ▁ll ama
    const int32_t want[] = { 1, 29871, 243, 162, 169, 156, 11148, 3304 };
    expect_ids(t, "\xF0\x9F\xA6\x99 llama", want, 8);
}

// A control token in the input text is matched as that single id only when
// parse_special is on; otherwise its characters are ordinary text.
static void test_special_token_needs_parse_special(tokenizer *t) {
    int32_t ids[16];
    int n = tok_encode(t, "</s>", ids, 16, false, true);
    assert(n == 1 && ids[0] == 2);

    n = tok_encode(t, "</s>", ids, 16, false, false);
    assert(n > 1);          // spelled out rather than matched
    assert(ids[0] != 2);
}

// Control tokens decode to nothing, so they never reach the output stream,
// but tok_raw still exposes their text for stop-sequence matching.
static void test_control_token_decodes_empty(tokenizer *t) {
    char buf[64];
    assert(tok_is_control(t, 2));
    assert(tok_decode(t, 2, buf, sizeof(buf)) == 0);
    assert(strcmp(tok_raw(t, 2), "</s>") == 0);
}

// Round-trip: decoding what was encoded returns the input, except that SPM
// prepends U+2581 to the first segment, which decodes back to a space.
static void test_spm_roundtrip_adds_space_prefix(tokenizer *t) {
    static const char *const texts[] = {
        "hello", "The quick brown fox.", "tokenization", "café", "\xF0\x9F\xA6\x99 llama",
    };
    for (size_t i = 0; i < sizeof(texts) / sizeof(*texts); i++) {
        int32_t ids[128];
        int n = tok_encode(t, texts[i], ids, 128, false, true);
        char out[512];
        int m = 0;
        for (int k = 0; k < n; k++)
            m += tok_decode(t, ids[k], out + m, (int)sizeof(out) - m);
        out[m] = 0;

        char want[512];
        snprintf(want, sizeof(want), " %s", texts[i]);
        if (strcmp(out, want) != 0) {
            fprintf(stderr, "%s: roundtrip(\"%s\") -> \"%s\", want \"%s\"\n",
                    current, texts[i], out, want);
            abort();
        }
    }
}

// ------------------------------------------------------------------ BPE

// Assert the pre-token split by naming the pieces the text must break into.
// Each piece is a single vocabulary entry in the BPE fixtures, so one id per
// piece means a misplaced boundary shows up directly.
static void expect_pieces(tokenizer *t, const char *text,
                          const char *const *pieces, int n_pieces) {
    int32_t want[32];
    for (int i = 0; i < n_pieces; i++) {
        want[i] = tok_find(t, pieces[i]);
        if (want[i] < 0) {
            fprintf(stderr, "%s: fixture lacks piece \"%s\"\n", current, pieces[i]);
            abort();
        }
    }
    int32_t got[32];
    int n = tok_encode(t, text, got, (int)(sizeof(got) / sizeof(*got)), false, true);
    if (n != n_pieces || memcmp(got, want, sizeof(int32_t) * n_pieces) != 0) {
        fprintf(stderr, "%s: encode(\"%s\"): got %d ids [", current, text, n);
        for (int i = 0; i < n; i++) fprintf(stderr, "%s%d", i ? ", " : "", got[i]);
        fprintf(stderr, "], want %d [", n_pieces);
        for (int i = 0; i < n_pieces; i++) fprintf(stderr, "%s%d", i ? ", " : "", want[i]);
        fprintf(stderr, "]\n");
        abort();
    }
}

// A single non-letter character leads a following letter run, so the boundary
// falls before "/end", not after it. The original GPT-2 rule split them apart.
static void test_bpe_punct_leads_letters(tokenizer *t) {
    static const char *const want[] = { "tokenization", "/end", "." };
    expect_pieces(t, "tokenization/end.", want, 3);
}

// \s*[\r\n]+ takes the whole newline run, so "\n\n" is one pre-token.
static void test_bpe_newline_run_is_one_token(tokenizer *t) {
    // "\xC4\x8A" is U+010A, the byte-mapped newline
    static const char *const want[] = { "a", "\xC4\x8A\xC4\x8A", "b" };
    expect_pieces(t, "a\n\nb", want, 3);
}

// Contractions split off ahead of the letter rule, and a leading space joins
// the word after them. "\xC4\xA0" is U+0120, the byte-mapped space.
static void test_bpe_contraction_and_space(tokenizer *t) {
    static const char *const want[] = { "I", "'ll", "\xC4\xA0go" };
    expect_pieces(t, "I'll go", want, 3);
}

// The digit rule is the one place llama-bpe and qwen2 genuinely differ:
// \p{N}{1,3} against \p{N}. Same vocabulary, same input, different split.
static void test_bpe_digit_grouping_llama3(tokenizer *t) {
    static const char *const want[] = { "123", "456", "789", "0" };
    expect_pieces(t, "1234567890", want, 4);
}

static void test_bpe_digit_grouping_qwen2(tokenizer *t) {
    static const char *const want[] = { "1","2","3","4","5","6","7","8","9","0" };
    expect_pieces(t, "1234567890", want, 10);
}

// BPE has no space prefix, so the round-trip is byte-exact. The byte-level
// alphabet covers any input, including the whitespace the split rules key on.
static void test_bpe_roundtrip_is_exact(tokenizer *t) {
    static const char *const texts[] = {
        "tokenization/end.", "I'll go", "a\n\nb", "1234567890", "x\ty  z",
    };
    for (size_t i = 0; i < sizeof(texts) / sizeof(*texts); i++) {
        int32_t ids[128];
        int n = tok_encode(t, texts[i], ids, 128, false, true);
        char out[512];
        int m = 0;
        for (int k = 0; k < n; k++)
            m += tok_decode(t, ids[k], out + m, (int)sizeof(out) - m);
        out[m] = 0;
        if (strcmp(out, texts[i]) != 0) {
            fprintf(stderr, "%s: roundtrip mismatch: got \"%s\"\n", current, out);
            abort();
        }
    }
}

// Under the original GPT-2 rules a leading non-letter does NOT join the word,
// so "/end" splits apart and "end" falls back to its byte pieces. This is the
// direct counterpart of test_bpe_punct_leads_letters on identical vocabulary.
static void test_bpe_punct_stays_split(tokenizer *t) {
    static const char *const want[] = { "tokenization", "/", "e", "n", "d", "." };
    expect_pieces(t, "tokenization/end.", want, 6);
}

// smollm keeps the original GPT-2 whitespace rules, so a newline run is not
// glued into one pre-token the way llama-bpe's \s*[\r\n]+ does.
static void test_bpe_newline_run_stays_split(tokenizer *t) {
    static const char *const want[] = { "a", "\xC4\x8A", "\xC4\x8A", "b" };
    expect_pieces(t, "a\n\nb", want, 4);
}

// Its Digits pass also bounds the whitespace rule: the run ends at the digit,
// so both spaces stay together where "  leading" would give one back.
static void test_bpe_digits_bound_whitespace(tokenizer *t) {
    static const char *const want[] = { "\xC4\xA0\xC4\xA0", "1", "2" };
    expect_pieces(t, "  12", want, 3);
}

// The plain GPT-2 rule (granite-docling, granite 4.2) against llama3 on two
// strings the differential corpus caught: U+2019 RIGHT SINGLE QUOTATION MARK
// and a Devanagari virama are [^\s\p{L}\p{N}] under both regexes, but only
// llama3's [^\r\n\p{L}\p{N}]?\p{L}+ lets one of them lead the next letter
// run. The pieces are byte-mapped UTF-8: "\xC3\xA2\xC4\xA2\xC4\xBB" is U+2019.
static void test_bpe_curly_apostrophe_gpt2(tokenizer *t) {
    static const char *const want[] = { "don", "\xC3\xA2\xC4\xA2\xC4\xBB", "t" };
    expect_pieces(t, "don\xE2\x80\x99t", want, 3);
}
static void test_bpe_curly_apostrophe_llama3(tokenizer *t) {
    static const char *const want[] = { "don", "\xC3\xA2\xC4\xA2\xC4\xBB\x74" };
    expect_pieces(t, "don\xE2\x80\x99t", want, 2);
}
// "िन" (DEVANAGARI VOWEL SIGN I, then LETTER NA): the mark is
// [^\s\p{L}\p{N}] under both regexes; llama3's [^\r\n\p{L}\p{N}]?\p{L}+ lets it
// lead the letter run, GPT-2's " ?\p{L}+" does not. Pieces are byte-mapped UTF-8.
static void test_bpe_devanagari_mark_gpt2(tokenizer *t) {
    static const char *const want[] = { "\xC3\xA0\xC2\xA4\xC2\xBF", "\xC3\xA0\xC2\xA4\xC2\xA8" };
    expect_pieces(t, "\xE0\xA4\xBF\xE0\xA4\xA8", want, 2);
}
static void test_bpe_devanagari_mark_llama3(tokenizer *t) {
    static const char *const want[] = { "\xC3\xA0\xC2\xA4\xC2\xBF\xC3\xA0\xC2\xA4\xC2\xA8" };
    expect_pieces(t, "\xE0\xA4\xBF\xE0\xA4\xA8", want, 1);
}

// "नि" (LETTER NA, then VOWEL SIGN I): under qwen35's [\p{L}\p{M}]+ the mark
// stays inside the run, under qwen2's \p{L}+ it splits off.
static void test_bpe_mark_inside_run_qwen35(tokenizer *t) {
    static const char *const want[] = { "\xC3\xA0\xC2\xA4\xC2\xA8\xC3\xA0\xC2\xA4\xC2\xBF" };
    expect_pieces(t, "\xE0\xA4\xA8\xE0\xA4\xBF", want, 1);
}
static void test_bpe_mark_inside_run_qwen2(tokenizer *t) {
    static const char *const want[] = { "\xC3\xA0\xC2\xA4\xC2\xA8", "\xC3\xA0\xC2\xA4\xC2\xBF" };
    expect_pieces(t, "\xE0\xA4\xA8\xE0\xA4\xBF", want, 2);
}

// GPT-2's \p{N}+ takes the whole digit run as one pre-token; the fixture
// vocabulary then merges it the same way llama3's three-digit split does.
static void test_bpe_digit_run_gpt2(tokenizer *t) {
    static const char *const want[] = { "123", "456", "789", "0" };
    expect_pieces(t, "1234567890", want, 4);
}

// NFC's canonical ordering (UAX #15, Unicode 3.11 D108-D109): a run of
// non-starters is put in non-decreasing combining-class order, and marks of
// one class keep their order. The expected text is written from that rule,
// not from this tokenizer: "x" + (U+0301 U+0300 U+0316) x m, classes 230 230
// 220, is "x" + U+0316 x m + (U+0301 U+0300) x m, and x composes with none of
// the three, so that is the NFC (python's unicodedata.normalize agrees). The
// interleaved 230 pair is what a sort that is not stable would swap. The
// longest run is the 2026-10-16 report's shape: the ordering was an insertion
// sort, O(r^2) in the run length: 128 KB of marks out of class order took
// 8.4 s in /v1/messages/count_tokens before the request reached inference,
// and this 256 KB run took about 8 s per fixture on an Apple M1.
static void test_nfc_canonical_order(tokenizer *t) {
    assert(t->nfc);
    static const int reps[] = { 1, 5, 10, 11, 16, 17, 100, 43690 };
    for (size_t r = 0; r < sizeof reps / sizeof *reps; r++) {
        int m = reps[r];
        size_t n = 1 + 6 * (size_t)m;
        char *in = malloc(n + 1), *want = malloc(n + 1);
        int32_t *a = malloc(sizeof(int32_t) * (n + 8)), *b = malloc(sizeof(int32_t) * (n + 8));
        assert(in && want && a && b);
        in[0] = want[0] = 'x';
        for (int i = 0; i < m; i++) {
            memcpy(in + 1 + 6 * i, "\xCC\x81\xCC\x80\xCC\x96", 6);   // 0301 0300 0316
            memcpy(want + 1 + 2 * i, "\xCC\x96", 2);                  // 0316 first
            memcpy(want + 1 + 2 * m + 4 * i, "\xCC\x81\xCC\x80", 4);  // then 0301 0300
        }
        in[n] = want[n] = 0;
        double t0 = plat_now();
        int na = tok_encode(t, in, a, (int)n + 8, false, false);
        double took = plat_now() - t0;
        int nb = tok_encode_raw(t, want, (int)n, b, (int)n + 8);
        if (na != nb || memcmp(a, b, sizeof(int32_t) * (size_t)(na > 0 ? na : 0))) {
            fprintf(stderr, "FAIL %s: NFC of %d mark triples is not the canonical order "
                    "(%d vs %d tokens)\n", current, m, na, nb);
            exit(1);
        }
        // linear work is a few milliseconds here; the quadratic sort was seconds
        if (took > 1.0) {
            fprintf(stderr, "FAIL %s: NFC of %zu bytes of marks took %.2f s\n",
                    current, n, took);
            exit(1);
        }
        free(in); free(want); free(a); free(b);
    }
}

// tok_encode_n reads n bytes, an interior U+0000 among them: a byte-level
// BPE writes byte 0x00 as U+0100 ("\xC4\x80"), as every publisher's
// ByteLevel does, where tok_encode's NUL-terminated text stops at it.
static void test_bpe_interior_nul(tokenizer *t) {
    int32_t got[8];
    int n = tok_encode_n(t, "a\0b", 3, got, 8, false, true);
    int32_t want[3] = { tok_find(t, "a"), tok_find(t, "\xC4\x80"), tok_find(t, "b") };
    assert(want[0] >= 0 && want[1] >= 0 && want[2] >= 0);
    if (n != 3 || memcmp(got, want, sizeof want) != 0) {
        fprintf(stderr, "%s: encode_n(\"a\\0b\"): %d ids, want [%d, %d, %d]\n",
                current, n, want[0], want[1], want[2]);
        abort();
    }
    assert(tok_encode(t, "a\0b", got, 8, false, true) == 1);
}

// The qwen35 fixture with header keys put in front of its own (gguf_get
// returns the first match): the split tokenizer_init chose, and the mark rule
// that split implies. The fixture's own array is back in place before close.
typedef struct { const char *key; const char *s; const char *const *arr; int n; } fake_kv;

static int qwen35_fixture_pre_with(const fake_kv *kvs, int n) {
    gguf_file g;
    if (!gguf_open(&g, "tests/fixtures/vocab-bpe-qwen35.gguf")) {
        fprintf(stderr, "cannot open the qwen35 fixture\n");
        exit(1);
    }
    gguf_kv *own = g.kv;
    uint64_t n_own = g.n_kv;
    gguf_kv *kv = calloc(n_own + (uint64_t)n, sizeof *kv);
    gg_str strs[8][4];
    assert(kv && n <= 8);
    for (int i = 0; i < n; i++) {
        kv[i].key = (char *)kvs[i].key;
        if (kvs[i].arr) {
            assert(kvs[i].n <= 4);
            for (int j = 0; j < kvs[i].n; j++)
                strs[i][j] = (gg_str){ strlen(kvs[i].arr[j]), (char *)kvs[i].arr[j] };
            kv[i].type = GGUF_T_ARR;
            kv[i].arr_type = GGUF_T_STR;
            kv[i].arr_n = (uint64_t)kvs[i].n;
            kv[i].arr_str = strs[i];
        } else {
            kv[i].type = GGUF_T_STR;
            kv[i].str = (gg_str){ strlen(kvs[i].s), (char *)kvs[i].s };
        }
    }
    memcpy(kv + n, own, n_own * sizeof *kv);
    g.kv = kv;
    g.n_kv = n_own + (uint64_t)n;
    tokenizer t;
    if (!tokenizer_init(&t, &g)) {
        fprintf(stderr, "tokenizer_init failed on the qwen35 fixture\n");
        exit(1);
    }
    int pre = t.pre;
    if (pre == TOK_PRE_QWEN2) test_bpe_mark_inside_run_qwen2(&t);
    else if (pre == TOK_PRE_QWEN35) test_bpe_mark_inside_run_qwen35(&t);
    tokenizer_free(&t);
    g.kv = own;
    g.n_kv = n_own;
    free(kv);
    gguf_close(&g);
    return pre;
}

// R4.27.5: a qwen35-labelled file of a model trained with the qwen2 split is
// told by what its converter wrote into the header, and every key of a rule
// must match: one missing or different keeps the qwen35 split.
static void test_qwen2_trained_rules(void) {
    static const char *const empero_tags[] = { "qwen3.6", "empero-ai", "distillation" };
    static const char *const other_tags[] = { "qwen3.6", "distillation" };
    const char *base = "https://huggingface.co/Qwen/Qwen3.6-35B-A3B";
    current = "tests/fixtures/vocab-bpe-qwen35.gguf (header rules)";
    assert(qwen35_fixture_pre_with(NULL, 0) == TOK_PRE_QWEN35);
    // openbmb's MiniCPM-V-4.7-35B-A3B
    fake_kv minicpm[] = { { "general.architecture", "qwen35moe", NULL, 0 },
                          { "general.name", "35a3_hf_v47_0923", NULL, 0 } };
    assert(qwen35_fixture_pre_with(minicpm, 2) == TOK_PRE_QWEN2);
    minicpm[0].s = "qwen35";
    assert(qwen35_fixture_pre_with(minicpm, 2) == TOK_PRE_QWEN35);
    // empero-ai's Qwen3.8-35B-A3B-Distill: name, tag and base together
    fake_kv empero[] = { { "general.architecture", "qwen35moe", NULL, 0 },
                         { "general.name", "Ours", NULL, 0 },
                         { "general.tags", NULL, empero_tags, 3 },
                         { "general.base_model.0.repo_url", base, NULL, 0 } };
    assert(qwen35_fixture_pre_with(empero, 4) == TOK_PRE_QWEN2);
    assert(qwen35_fixture_pre_with(empero, 3) == TOK_PRE_QWEN35);   // no base
    empero[2].arr = other_tags;
    empero[2].n = 2;
    assert(qwen35_fixture_pre_with(empero, 4) == TOK_PRE_QWEN35);   // no tag
    empero[2].arr = empero_tags;
    empero[2].n = 3;
    empero[3].s = "https://huggingface.co/Qwen/Qwen3.5-35B-A3B";
    assert(qwen35_fixture_pre_with(empero, 4) == TOK_PRE_QWEN35);   // another base
    // the earlier rule, by architecture
    fake_kv clef[] = { { "general.architecture", "clef", NULL, 0 } };
    assert(qwen35_fixture_pre_with(clef, 1) == TOK_PRE_QWEN2);
    // the project's Clef backbone, a qwen35 file by its name; the name on
    // another architecture leaves the declared split
    fake_kv backbone[] = { { "general.architecture", "qwen35", NULL, 0 },
                           { "general.name", "Clef Backbone View", NULL, 0 } };
    assert(qwen35_fixture_pre_with(backbone, 2) == TOK_PRE_QWEN2);
    backbone[0].s = "qwen35moe";
    assert(qwen35_fixture_pre_with(backbone, 2) == TOK_PRE_QWEN35);
}

static void run_bpe_fixture(const char *path, int pre, void (*digits)(tokenizer *)) {
    current = path;
    gguf_file g;
    if (!gguf_open(&g, path)) {
        fprintf(stderr, "cannot open fixture %s\n", path);
        exit(1);
    }
    tokenizer t;
    if (!tokenizer_init(&t, &g)) {
        fprintf(stderr, "tokenizer_init failed on %s\n", path);
        exit(1);
    }
    assert(t.model == TOK_BPE);
    assert(t.pre == pre);
    test_bpe_interior_nul(&t);

    if (pre == TOK_PRE_SMOLLM || pre == TOK_PRE_GPT2) {
        // smollm and granite-docling keep the original GPT-2 rules; the others
        // use the newer regex
        test_bpe_punct_stays_split(&t);
        test_bpe_newline_run_stays_split(&t);
        // smollm's single-digit rule; GPT-2's " ?\p{N}+" keeps " 12" together
        if (pre == TOK_PRE_SMOLLM) test_bpe_digits_bound_whitespace(&t);
    } else {
        test_bpe_punct_leads_letters(&t);
        test_bpe_newline_run_is_one_token(&t);
    }
    if (pre == TOK_PRE_GPT2) {
        test_bpe_curly_apostrophe_gpt2(&t);
        test_bpe_devanagari_mark_gpt2(&t);
    } else if (pre == TOK_PRE_LLAMA3 || pre == TOK_PRE_QWEN35 || pre == TOK_PRE_QWEN2) {
        // the same leading-character clause; qwen35 additionally keeps a mark
        // INSIDE a letter run, which this pair does not distinguish (see
        // test_bpe_mark_inside_run_*)
        test_bpe_curly_apostrophe_llama3(&t);
        test_bpe_devanagari_mark_llama3(&t);
    }
    if (pre == TOK_PRE_QWEN35) test_bpe_mark_inside_run_qwen35(&t);
    else if (pre == TOK_PRE_QWEN2) test_bpe_mark_inside_run_qwen2(&t);
    if (pre == TOK_PRE_QWEN35 || pre == TOK_PRE_QWEN2) test_nfc_canonical_order(&t);
    test_bpe_contraction_and_space(&t);
    test_bpe_roundtrip_is_exact(&t);
    digits(&t);

    tokenizer_free(&t);
    gguf_close(&g);
}

// gemma4's normalizer rewrites a space to U+2581 before any merging, so a
// space becomes a piece of its own rather than a prefix on the next word.
static void test_bpe_spm_space_becomes_metaspace(tokenizer *t) {
    static const char *const want[] = { "a", "\xE2\x96\x81", "b" };
    expect_pieces(t, "a b", want, 3);
}

// Merges still run normally over raw UTF-8, with no byte->unicode mapping.
static void test_bpe_spm_merges_run(tokenizer *t) {
    static const char *const want[] = { "hello" };
    expect_pieces(t, "hello", want, 1);
}

// The real gemma-4 vocabulary has no literal CR piece, so CR must fall back to
// its <0x0D> byte token. Dropping it silently loses input: runner and the
// HuggingFace reference disagreed on 11 of the 721 corpus strings for exactly
// this reason, every one of them containing CR.
static void test_bpe_spm_byte_fallback_single(tokenizer *t) {
    static const char *const want[] = { "<0x0D>" };
    expect_pieces(t, "\r", want, 1);
}

// A multi-byte codepoint with no piece of its own decomposes to one <0xNN>
// token per UTF-8 byte, in order. U+00A0 (NBSP) is the corpus case.
static void test_bpe_spm_byte_fallback_multibyte(tokenizer *t) {
    static const char *const want[] = { "a", "<0xC2>", "<0xA0>", "b" };
    expect_pieces(t, "a\xC2\xA0" "b", want, 4);
}

static void run_bpe_spm_fixture(const char *path) {
    current = path;
    gguf_file g;
    if (!gguf_open(&g, path)) {
        fprintf(stderr, "cannot open fixture %s\n", path);
        exit(1);
    }
    tokenizer t;
    if (!tokenizer_init(&t, &g)) {
        fprintf(stderr, "tokenizer_init failed on %s\n", path);
        exit(1);
    }
    assert(t.model == TOK_BPE_SPM);

    test_bpe_spm_space_becomes_metaspace(&t);
    test_bpe_spm_merges_run(&t);
    test_bpe_spm_byte_fallback_single(&t);
    test_bpe_spm_byte_fallback_multibyte(&t);

    tokenizer_free(&t);
    gguf_close(&g);
}

// ------------------------------------------------- special-token matching
//
// tok_encode probes for a special token at every byte offset of the input, and
// the committed vocabulary fixtures carry two or three specials that all begin
// with '<' — so nothing here covered a special that starts with a tab, a
// space, a letter, or one special that is a prefix of another. Real vocabs do:
// gemma-3 ships 6,414 (HTML tags, <unusedNNN>, and whitespace runs of every
// length from 1 to 31, which begin with ' ', '\t' and '\n').
//
// The vocabulary is assembled here rather than committed, because what is
// being checked is the matching rule, not any real model's pieces.
typedef struct { unsigned char *b; size_t n, cap; } gbuf;
static void gput(gbuf *w, const void *p, size_t n) {
    if (w->n + n > w->cap) {
        w->cap = (w->n + n) * 2 + 64;
        w->b = realloc(w->b, w->cap);
        assert(w->b);
    }
    memcpy(w->b + w->n, p, n);
    w->n += n;
}
static void gu32(gbuf *w, uint32_t v) { gput(w, &v, 4); }
static void gu64(gbuf *w, uint64_t v) { gput(w, &v, 8); }
static void gstr(gbuf *w, const char *s) { gu64(w, strlen(s)); gput(w, s, strlen(s)); }
static void gkey(gbuf *w, const char *k, uint32_t type) { gstr(w, k); gu32(w, type); }

// Specials spanning six different first bytes, plus "ABC"/"ABCD" sharing one:
// the longer must win, which is the rule the ordering inside a first-byte
// group exists to preserve.
static const char *const SPECIALS[] = {
    "<|im_start|>", "<|im_end|>", "[INST]", "\t\t", "\n\n", "   ", "ABC", "ABCD",
};
#define N_SPECIALS ((int)(sizeof(SPECIALS) / sizeof(*SPECIALS)))
static const char *const PIECES[] = { "h", "o", "A", "B", "C", "D" };
#define N_PIECES ((int)(sizeof(PIECES) / sizeof(*PIECES)))

static void write_special_fixture(const char *path) {
    gbuf kv = {0};
    uint64_t nkv = 0;
    gkey(&kv, "general.architecture", GGUF_T_STR); gstr(&kv, "llama"); nkv++;
    gkey(&kv, "tokenizer.ggml.model", GGUF_T_STR); gstr(&kv, "llama"); nkv++;

    int n_tok = 1 + N_PIECES + N_SPECIALS;
    gkey(&kv, "tokenizer.ggml.tokens", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, (uint64_t)n_tok);
    gstr(&kv, "<unk>");
    for (int i = 0; i < N_PIECES; i++) gstr(&kv, PIECES[i]);
    for (int i = 0; i < N_SPECIALS; i++) gstr(&kv, SPECIALS[i]);
    nkv++;

    gkey(&kv, "tokenizer.ggml.token_type", GGUF_T_ARR);
    gu32(&kv, GGUF_T_I32); gu64(&kv, (uint64_t)n_tok);
    gu32(&kv, 2);                                            // <unk>
    for (int i = 0; i < N_PIECES; i++) gu32(&kv, 1);         // normal
    for (int i = 0; i < N_SPECIALS; i++) gu32(&kv, 4);       // user-defined
    nkv++;

    gkey(&kv, "tokenizer.ggml.scores", GGUF_T_ARR);
    gu32(&kv, GGUF_T_F32); gu64(&kv, (uint64_t)n_tok);
    for (int i = 0; i < n_tok; i++) { float z = 0.0f; gput(&kv, &z, 4); }
    nkv++;

    gkey(&kv, "tokenizer.ggml.unknown_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.bos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.eos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.add_bos_token", GGUF_T_BOOL);
    { unsigned char f = 0; gput(&kv, &f, 1); } nkv++;
    gkey(&kv, "tokenizer.ggml.add_space_prefix", GGUF_T_BOOL);
    { unsigned char f = 0; gput(&kv, &f, 1); } nkv++;

    gbuf w = {0};
    gu32(&w, 0x46554747); gu32(&w, 3); gu64(&w, 0); gu64(&w, nkv);
    gput(&w, kv.b, kv.n);
    while (w.n % 32) { unsigned char z = 0; gput(&w, &z, 1); }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(kv.b); free(w.b);
}

static void test_special_matching_across_first_bytes(void) {
    const char *path = "tok-specials.gguf";
    write_special_fixture(path);
    current = path;
    gguf_file g;
    assert(gguf_open(&g, path));
    tokenizer t;
    assert(tokenizer_init(&t, &g));
    assert(t.n_special == N_SPECIALS);

    int32_t ids[32];
    for (int i = 0; i < N_SPECIALS; i++) {
        int want = tok_find(&t, SPECIALS[i]);
        assert(want >= 0);
        // alone
        int n = tok_encode(&t, SPECIALS[i], ids, 32, false, true);
        if (n != 1 || ids[0] != want) {
            fprintf(stderr, "%s: encode(\"%s\") gave %d ids, first %d, want 1 x %d\n",
                    current, SPECIALS[i], n, n > 0 ? ids[0] : -1, want);
            abort();
        }
        // between ordinary pieces, and twice in a row
        char text[64];
        snprintf(text, sizeof(text), "h%s%so", SPECIALS[i], SPECIALS[i]);
        n = tok_encode(&t, text, ids, 32, false, true);
        assert(n == 4);
        assert(ids[0] == tok_find(&t, "h") && ids[1] == want && ids[2] == want &&
               ids[3] == tok_find(&t, "o"));
    }

    // "ABCD" must beat "ABC": both live in the same first-byte group, and the
    // longest match wins wherever the group is scanned from.
    int n = tok_encode(&t, "ABCD", ids, 32, false, true);
    assert(n == 1 && ids[0] == tok_find(&t, "ABCD"));
    n = tok_encode(&t, "ABCB", ids, 32, false, true);
    assert(n == 2 && ids[0] == tok_find(&t, "ABC") && ids[1] == tok_find(&t, "B"));

    tokenizer_free(&t);
    gguf_close(&g);
    remove(path);
}

// Whether a file without tokenizer.ggml.add_bos_token gets a BOS: what its
// family's own tokenizer does. SentencePiece and the Llama 3 ("llama-bpe")
// and Tekken BPE families prepend one; the other BPE families do not; an
// explicit key wins either way. Llama 3 conversions commonly omit the key,
// and until 2026-10-21 that ran their prompts with no BOS at all.
static void write_bos_fixture(const char *path, const char *model, const char *pre,
                              int add_bos /* -1: no key */) {
    static const char *const toks[] = { "<s>", "h", "o", "ho" };
    gbuf kv = {0};
    uint64_t nkv = 0;
    gkey(&kv, "general.architecture", GGUF_T_STR); gstr(&kv, "llama"); nkv++;
    gkey(&kv, "tokenizer.ggml.model", GGUF_T_STR); gstr(&kv, model); nkv++;
    if (pre) { gkey(&kv, "tokenizer.ggml.pre", GGUF_T_STR); gstr(&kv, pre); nkv++; }
    gkey(&kv, "tokenizer.ggml.tokens", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, 4);
    for (int i = 0; i < 4; i++) gstr(&kv, toks[i]);
    nkv++;
    gkey(&kv, "tokenizer.ggml.token_type", GGUF_T_ARR);
    gu32(&kv, GGUF_T_I32); gu64(&kv, 4);
    gu32(&kv, 3); gu32(&kv, 1); gu32(&kv, 1); gu32(&kv, 1);   // control, normal x3
    nkv++;
    gkey(&kv, "tokenizer.ggml.scores", GGUF_T_ARR);
    gu32(&kv, GGUF_T_F32); gu64(&kv, 4);
    for (int i = 0; i < 4; i++) { float z = (float)i; gput(&kv, &z, 4); }
    nkv++;
    gkey(&kv, "tokenizer.ggml.merges", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, 1); gstr(&kv, "h o");
    nkv++;
    gkey(&kv, "tokenizer.ggml.bos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.eos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    if (add_bos >= 0) {
        gkey(&kv, "tokenizer.ggml.add_bos_token", GGUF_T_BOOL);
        unsigned char f = (unsigned char)add_bos; gput(&kv, &f, 1); nkv++;
    }
    gbuf w = {0};
    gu32(&w, 0x46554747); gu32(&w, 3); gu64(&w, 0); gu64(&w, nkv);
    gput(&w, kv.b, kv.n);
    while (w.n % 32) { unsigned char z = 0; gput(&w, &z, 1); }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(kv.b); free(w.b);
}

static void test_bos_default_follows_the_family(void) {
    static const struct { const char *model, *pre; int key; bool bos; } cases[] = {
        { "gpt2",  "llama-bpe", -1, true  },   // Llama 3, no key: <|begin_of_text|>
        { "gpt2",  "tekken",    -1, true  },   // Mistral Tekken, no key: <s>
        { "gpt2",  "pixtral",   -1, false },   // Tekken's split, but its publisher adds no BOS
        { "gpt2",  "qwen2",     -1, false },   // Qwen: no BOS
        { "gpt2",  "smollm",    -1, false },
        { "gpt2",  NULL,        -1, false },   // plain GPT-2
        { "gpt2",  "llama-bpe",  0, false },   // the key wins
        { "gpt2",  "qwen2",      1, true  },
        { "llama", NULL,        -1, true  },   // SentencePiece
        { "llama", NULL,         0, false },
    };
    const char *path = "tok-bos.gguf";
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        write_bos_fixture(path, cases[i].model, cases[i].pre, cases[i].key);
        current = path;
        gguf_file g;
        assert(gguf_open(&g, path));
        tokenizer t;
        assert(tokenizer_init(&t, &g));
        int32_t ids[8];
        int n = tok_encode(&t, "ho", ids, 8, true, false);
        bool got = n > 0 && ids[0] == 0;
        if (t.add_bos != cases[i].bos || got != cases[i].bos) {
            fprintf(stderr, "bos default: model %s pre %s key %d: add_bos %d, first id %d, want %d\n",
                    cases[i].model, cases[i].pre ? cases[i].pre : "(none)", cases[i].key,
                    t.add_bos, n > 0 ? ids[0] : -1, cases[i].bos);
            abort();
        }
        tokenizer_free(&t);
        gguf_close(&g);
    }
    remove(path);
}

// tokenizer.ggml.pre chooses a plain BPE vocabulary's split. "pixtral" is
// llama.cpp's name for the Tekken regex (Nemotron 3.5 Lightning ships it; it
// fell to GPT-2 before, 571 of the 721 corpus strings matching the
// publisher's tokenizer instead of all 721). A name with no rule keeps GPT-2 and is recorded,
// sanitized, for the load line and --doctor; SentencePiece and an absent key
// record nothing.
static void test_pre_names_choose_the_split(void) {
    static const struct { const char *model, *pre; int split; const char *unknown; } cases[] = {
        { "gpt2",  "pixtral",    TOK_PRE_TEKKEN, ""          },
        { "gpt2",  "tekken",     TOK_PRE_TEKKEN, ""          },
        { "gpt2",  "llama-bpe",  TOK_PRE_LLAMA3, ""          },
        { "gpt2",  "made-up",    TOK_PRE_GPT2,   "made-up"   },
        { "gpt2",  "odd\"na me", TOK_PRE_GPT2,   "odd?na?me" },
        { "gpt2",  NULL,         TOK_PRE_GPT2,   ""          },
        { "llama", "made-up",    TOK_PRE_GPT2,   ""          },
    };
    const char *path = "tok-pre.gguf";
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        write_bos_fixture(path, cases[i].model, cases[i].pre, -1);
        current = path;
        gguf_file g;
        assert(gguf_open(&g, path));
        tokenizer t;
        assert(tokenizer_init(&t, &g));
        if (t.pre != cases[i].split || strcmp(t.pre_unknown, cases[i].unknown) != 0) {
            fprintf(stderr, "pre: model %s pre %s: split %d unknown '%s', want %d '%s'\n",
                    cases[i].model, cases[i].pre ? cases[i].pre : "(none)", t.pre,
                    t.pre_unknown, cases[i].split, cases[i].unknown);
            abort();
        }
        tokenizer_free(&t);
        gguf_close(&g);
    }
    remove(path);
}

// The ids that end a turn (tok_stop_ids). A spelling Runner knows counts only
// when the token is control or user-defined: Qwen3's and Gemma 4's
// vocabularies hold "</s>" as an ordinary token that their tokenizers never
// produce from text, and a model that samples it is writing text. The file's
// own tokenizer.ggml.eog_token_ids count whatever their type, except
// Harmony's <|end|>, and an id outside the vocabulary refuses the file.
static const char *STOP_VOCAB[] = { "<unk>", "<s>", "</s>", "<|im_end|>",
                                    "<|tool_response>", "<|user|>", "<|end|>",
                                    "<|eos|>", "a", "<|return|>",
                                    "<|tools_suffix|>" };
static const int STOP_TYPES[] = { 2, 3, 1, 3, 4, 3, 3, 3, 1, 3, 3 };
enum { N_STOP_VOCAB = 11, STOP_EOS = 7 };

static void write_stop_fixture(const char *path, const char *arch, bool types,
                               const int *eog, int n_eog) {
    gbuf kv = {0};
    uint64_t nkv = 0;
    gkey(&kv, "general.architecture", GGUF_T_STR); gstr(&kv, arch); nkv++;
    gkey(&kv, "tokenizer.ggml.model", GGUF_T_STR); gstr(&kv, "llama"); nkv++;
    gkey(&kv, "tokenizer.ggml.tokens", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, N_STOP_VOCAB);
    for (int i = 0; i < N_STOP_VOCAB; i++) gstr(&kv, STOP_VOCAB[i]);
    nkv++;
    if (types) {
        gkey(&kv, "tokenizer.ggml.token_type", GGUF_T_ARR);
        gu32(&kv, GGUF_T_I32); gu64(&kv, N_STOP_VOCAB);
        for (int i = 0; i < N_STOP_VOCAB; i++) gu32(&kv, (uint32_t)STOP_TYPES[i]);
        nkv++;
    }
    if (eog) {
        gkey(&kv, "tokenizer.ggml.eog_token_ids", GGUF_T_ARR);
        gu32(&kv, GGUF_T_I32); gu64(&kv, (uint64_t)n_eog);
        for (int i = 0; i < n_eog; i++) gu32(&kv, (uint32_t)eog[i]);
        nkv++;
    }
    gkey(&kv, "tokenizer.ggml.unknown_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.bos_token_id", GGUF_T_U32); gu32(&kv, 1); nkv++;
    gkey(&kv, "tokenizer.ggml.eos_token_id", GGUF_T_U32); gu32(&kv, STOP_EOS); nkv++;
    gbuf w = {0};
    gu32(&w, 0x46554747); gu32(&w, 3); gu64(&w, 0); gu64(&w, nkv);
    gput(&w, kv.b, kv.n);
    while (w.n % 32) { unsigned char z = 0; gput(&w, &z, 1); }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(kv.b); free(w.b);
}

// The stop set of a fixture as a bitmask over its eleven ids; -1 when the
// tokenizer refuses the file.
static int stop_mask(const char *arch, bool types, const int *eog, int n_eog) {
    const char *path = "tok-stops.gguf";
    write_stop_fixture(path, arch, types, eog, n_eog);
    gguf_file g;
    assert(gguf_open(&g, path));
    tokenizer t;
    int mask = -1;
    if (tokenizer_init(&t, &g)) {
        int ids[TOK_STOP_MAX];
        int n = tok_stop_ids(&t, arch, ids, TOK_STOP_MAX);
        mask = 0;
        for (int i = 0; i < n; i++) mask |= 1 << ids[i];
        tokenizer_free(&t);
    }
    gguf_close(&g);
    remove(path);
    return mask;
}

static void test_stops_follow_type_and_declaration(void) {
    const int B = 1;
    // known spellings: eos, <|im_end|>, <|tool_response>, <|end|>; not the
    // ordinary "</s>" (id 2), not <|user|> (no spelling rule names it)
    int base = B << STOP_EOS | B << 3 | B << 4 | B << 6;
    int got = stop_mask("llama", true, NULL, 0);
    if (got != base) { fprintf(stderr, "stops %#x, want %#x\n", got, base); abort(); }
    // a file without token types cannot tell "</s>" apart, so it stays a stop
    assert(stop_mask("llama", false, NULL, 0) == (base | B << 2));
    // the file's eog ids count whatever their type, the ordinary one too
    int eog[] = { 5, 2 };
    assert(stop_mask("llama", true, eog, 2) == (base | B << 5 | B << 2));
    // gpt-oss: <|end|> stays out even when the file declares it; <|return|> in
    int heog[] = { 6, 9 };
    assert(stop_mask("gpt-oss", true, heog, 2) ==
           (B << STOP_EOS | B << 3 | B << 4 | B << 9));
    // apertus ends a turn at the token that closes its tool call: the
    // publisher's generation_config lists it as eos, the files declare only
    // <|assistant_end|>. No other family stops on it (base has no bit 10).
    assert(stop_mask("apertus", true, NULL, 0) == (base | B << 10));
    // an eog id outside the vocabulary refuses the file
    int bad[] = { 5, N_STOP_VOCAB };
    assert(stop_mask("llama", true, bad, 2) == -1);
    // so does a list longer than TOK_EOG_MAX; one at the cap is read whole
    int many[TOK_EOG_MAX + 1];
    for (int i = 0; i <= TOK_EOG_MAX; i++) many[i] = 5;
    many[TOK_EOG_MAX - 1] = 2;
    assert(stop_mask("llama", true, many, TOK_EOG_MAX) == (base | B << 5 | B << 2));
    assert(stop_mask("llama", true, many, TOK_EOG_MAX + 1) == -1);
}

// Whether a BPE family takes a pre-token that is itself a vocabulary entry
// whole, before any merge: the publishers' tokenizer.json "ignore_merges".
// The fixture holds "hop" but only the merge "h o", so the merges build
// "ho" + "p" and the whole-word rule reads "hop" (LFM2.5-8B-A1B's " läsa"
// was " l" + "äs" + "a"). A control token's text is never taken whole.
static void write_merge_fixture(const char *path, const char *pre) {
    static const char *const toks[] = { "<s>", "h", "o", "p", "ho", "hop", "hp" };
    const int nt = (int)(sizeof(toks) / sizeof(*toks));
    gbuf kv = {0};
    uint64_t nkv = 0;
    gkey(&kv, "general.architecture", GGUF_T_STR); gstr(&kv, "llama"); nkv++;
    gkey(&kv, "tokenizer.ggml.model", GGUF_T_STR); gstr(&kv, "gpt2"); nkv++;
    gkey(&kv, "tokenizer.ggml.pre", GGUF_T_STR); gstr(&kv, pre); nkv++;
    gkey(&kv, "tokenizer.ggml.tokens", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, (uint64_t)nt);
    for (int i = 0; i < nt; i++) gstr(&kv, toks[i]);
    nkv++;
    gkey(&kv, "tokenizer.ggml.token_type", GGUF_T_ARR);
    gu32(&kv, GGUF_T_I32); gu64(&kv, (uint64_t)nt);
    for (int i = 0; i < nt; i++) gu32(&kv, i == 0 || i == 6 ? 3 : 1);   // <s> and "hp" control
    nkv++;
    gkey(&kv, "tokenizer.ggml.merges", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, 1); gstr(&kv, "h o");
    nkv++;
    gkey(&kv, "tokenizer.ggml.bos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.eos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gbuf w = {0};
    gu32(&w, 0x46554747); gu32(&w, 3); gu64(&w, 0); gu64(&w, nkv);
    gput(&w, kv.b, kv.n);
    while (w.n % 32) { unsigned char z = 0; gput(&w, &z, 1); }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(kv.b); free(w.b);
}

// A merge whose key passes 512 bytes: 256 spaces are 256 "Ġ" (two bytes
// each), built by doubling merges whose last key is 513 bytes. Until
// 2026-10-30 a key that long was skipped, and the run came out as two
// 128-space tokens (MiniCPM5's vocabulary has the 256-space one).
static void test_bpe_long_merge_key(void) {
    enum { LEVELS = 9 };                    // runs of 1, 2, 4, ... 256
    char *toks[LEVELS];
    for (int k = 0; k < LEVELS; k++) {
        int n = 1 << k;
        toks[k] = malloc((size_t)n * 2 + 1);
        for (int i = 0; i < n; i++) memcpy(toks[k] + 2 * i, "\xC4\xA0", 2);
        toks[k][n * 2] = 0;
    }
    gbuf kv = {0};
    uint64_t nkv = 0;
    gkey(&kv, "general.architecture", GGUF_T_STR); gstr(&kv, "llama"); nkv++;
    gkey(&kv, "tokenizer.ggml.model", GGUF_T_STR); gstr(&kv, "gpt2"); nkv++;
    gkey(&kv, "tokenizer.ggml.pre", GGUF_T_STR); gstr(&kv, "qwen2"); nkv++;
    gkey(&kv, "tokenizer.ggml.tokens", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, LEVELS + 1);
    gstr(&kv, "<s>");
    for (int k = 0; k < LEVELS; k++) gstr(&kv, toks[k]);
    nkv++;
    gkey(&kv, "tokenizer.ggml.token_type", GGUF_T_ARR);
    gu32(&kv, GGUF_T_I32); gu64(&kv, LEVELS + 1);
    gu32(&kv, 3);
    for (int k = 0; k < LEVELS; k++) gu32(&kv, 1);
    nkv++;
    gkey(&kv, "tokenizer.ggml.merges", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, LEVELS - 1);
    for (int k = 0; k + 1 < LEVELS; k++) {
        size_t n = strlen(toks[k]);
        char *m = malloc(2 * n + 2);
        memcpy(m, toks[k], n); m[n] = ' '; memcpy(m + n + 1, toks[k], n); m[2 * n + 1] = 0;
        gstr(&kv, m);
        free(m);
    }
    nkv++;
    gkey(&kv, "tokenizer.ggml.bos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gkey(&kv, "tokenizer.ggml.eos_token_id", GGUF_T_U32); gu32(&kv, 0); nkv++;
    gbuf w = {0};
    gu32(&w, 0x46554747); gu32(&w, 3); gu64(&w, 0); gu64(&w, nkv);
    gput(&w, kv.b, kv.n);
    while (w.n % 32) { unsigned char z = 0; gput(&w, &z, 1); }
    const char *path = "tok-long-merge.gguf";
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(kv.b); free(w.b);
    for (int k = 0; k < LEVELS; k++) free(toks[k]);

    current = path;
    gguf_file g;
    assert(gguf_open(&g, path));
    tokenizer t;
    assert(tokenizer_init(&t, &g));
    char text[257];
    memset(text, ' ', 256);
    text[256] = 0;
    int32_t got[8];
    int n = tok_encode(&t, text, got, 8, false, true);
    if (n != 1 || got[0] != LEVELS) {
        fprintf(stderr, "long merge: 256 spaces gave %d tokens (first %d), want [%d]\n",
                n, n > 0 ? got[0] : -1, LEVELS);
        abort();
    }
    tokenizer_free(&t);
    gguf_close(&g);
    remove(path);
}

static void test_ignore_merges_follows_the_family(void) {
    static const struct { const char *pre; bool whole; } cases[] = {
        { "llama-bpe", true },
        { "llama4",    true },
        { "gpt-4o",    true },
        { "tekken",    true },
        { "pixtral",   true },
        { "lfm2",      true },
        { "dbrx",      false },
        { "qwen2",     false },
        { "smollm",    false },
        { "flint",     false },
    };
    const char *path = "tok-merges.gguf";
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        write_merge_fixture(path, cases[i].pre);
        current = path;
        gguf_file g;
        assert(gguf_open(&g, path));
        tokenizer t;
        assert(tokenizer_init(&t, &g));
        int32_t got[8];
        int n = tok_encode(&t, "hop", got, 8, false, true);
        bool whole = n == 1 && got[0] == 5;
        bool merged = n == 2 && got[0] == 4 && got[1] == 3;
        int m = tok_encode(&t, "hp", got + 2, 6, false, false);
        if (whole != cases[i].whole || (!whole && !merged) || t.ignore_merges != cases[i].whole ||
            m != 2 || got[2] != 1 || got[3] != 3) {
            fprintf(stderr, "ignore_merges: pre %s: \"hop\" gave %d ids, "
                            "\"hp\" %d, want %s\n", cases[i].pre, n, m,
                    cases[i].whole ? "the whole word" : "the merges");
            abort();
        }
        tokenizer_free(&t);
        gguf_close(&g);
    }
    remove(path);
}

// R4.50.13: BPE merge-output CONTROL tokens (excluding bos/eos/unk/eog) are
// demoted to USER_DEFINED so decode renders them while preserving added-token
// match-first encoding parity with the publisher's tokenizer.json.
static void test_r45013_control_merge_repair(void) {
    // 0:<|endoftext|>(CTRL,bos/eos), 1:<think>(CTRL,not merge), 2:eog_merge(CTRL,eog),
    // 3..14: single chars p,y,t,h,o,n,i,c,M,a,s,Ġ(U+0120),
    // 15..23: BPE merges py,pyt,pyth,pytho,python(CTRL->USER_DEFINED),ic,
    //         Ġpython(NORMAL),Ma..Mathias(CTRL->USER_DEFINED),ĠMathias(NORMAL)
    static const char *const toks[] = {
        "<|endoftext|>", "<think>", "ab",
        "a", "b", "c", "h", "i", "n", "o", "p", "s", "t", "y", "M", "\xC4\xA0",
        "py", "pyt", "pyth", "pytho", "python", "ic", "\xC4\xA0python",
        "Ma", "Mat", "Math", "Mathi", "Mathia", "Mathias", "\xC4\xA0Mathias",
    };
    enum {
        ID_EOS = 0, ID_THINK = 1, ID_EOG_MERGE = 2,
        ID_C = 5, ID_G = 15, ID_PYTHON = 20, ID_IC = 21, ID_GPYTHON = 22,
        ID_MATHIAS = 28, ID_GMATHIAS = 29,
        NTOK = (int)(sizeof(toks) / sizeof(*toks))
    };
    static const char *const merges[] = {
        "a b",
        "p y", "py t", "pyt h", "pyth o", "pytho n",
        "i c", "\xC4\xA0 python",
        "M a", "Ma t", "Mat h", "Math i", "Mathi a", "Mathia s", "\xC4\xA0 Mathias",
    };
    enum { NMERGES = (int)(sizeof(merges) / sizeof(*merges)) };
    int32_t ttype[NTOK];
    for (int i = 0; i < NTOK; i++) ttype[i] = 1;
    ttype[ID_EOS] = 3;
    ttype[ID_THINK] = 3;
    ttype[ID_EOG_MERGE] = 3;
    ttype[ID_PYTHON] = 3;
    ttype[ID_MATHIAS] = 3;

    gbuf kv = {0};
    uint64_t nkv = 0;
    gkey(&kv, "general.architecture", GGUF_T_STR); gstr(&kv, "llama"); nkv++;
    gkey(&kv, "tokenizer.ggml.model", GGUF_T_STR); gstr(&kv, "gpt2"); nkv++;
    gkey(&kv, "tokenizer.ggml.pre", GGUF_T_STR); gstr(&kv, "lfm2"); nkv++;
    gkey(&kv, "tokenizer.ggml.tokens", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, NTOK);
    for (int i = 0; i < NTOK; i++) gstr(&kv, toks[i]);
    nkv++;
    gkey(&kv, "tokenizer.ggml.token_type", GGUF_T_ARR);
    gu32(&kv, GGUF_T_I32); gu64(&kv, NTOK);
    for (int i = 0; i < NTOK; i++) gu32(&kv, (uint32_t)ttype[i]);
    nkv++;
    gkey(&kv, "tokenizer.ggml.merges", GGUF_T_ARR);
    gu32(&kv, GGUF_T_STR); gu64(&kv, NMERGES);
    for (int i = 0; i < NMERGES; i++) gstr(&kv, merges[i]);
    nkv++;
    gkey(&kv, "tokenizer.ggml.bos_token_id", GGUF_T_U32); gu32(&kv, ID_EOS); nkv++;
    gkey(&kv, "tokenizer.ggml.eos_token_id", GGUF_T_U32); gu32(&kv, ID_EOS); nkv++;
    gkey(&kv, "tokenizer.ggml.eog_token_ids", GGUF_T_ARR);
    gu32(&kv, GGUF_T_I32); gu64(&kv, 1); gu32(&kv, ID_EOG_MERGE); nkv++;

    gbuf w = {0};
    gu32(&w, 0x46554747); gu32(&w, 3); gu64(&w, 0); gu64(&w, nkv);
    gput(&w, kv.b, kv.n);
    while (w.n % 32) { unsigned char z = 0; gput(&w, &z, 1); }
    const char *path = "tok-r45013-repair.gguf";
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f);
    free(kv.b); free(w.b);

    current = path;
    gguf_file g;
    assert(gguf_open(&g, path));

    // 1. Default (repair ON): python and Mathias demoted to USER_DEFINED;
    //    eos, non-merge <think>, and declared eog_merge stay CONTROL.
    tok_repair_pin(1);
    tokenizer t;
    assert(tokenizer_init(&t, &g));
    assert(t.n_repaired_ctrl_total == 2);
    assert(t.n_repaired_ctrl == 2);
    assert(t.repaired_ctrl_ids[0] == ID_PYTHON);
    assert(t.repaired_ctrl_ids[1] == ID_MATHIAS);
    assert(tok_is_control(&t, ID_EOS));
    assert(tok_is_control(&t, ID_THINK));
    assert(tok_is_control(&t, ID_EOG_MERGE));
    assert(!tok_is_control(&t, ID_PYTHON) && tok_is_special(&t, ID_PYTHON));
    assert(!tok_is_control(&t, ID_MATHIAS) && tok_is_special(&t, ID_MATHIAS));

    char buf[256];
    int dn = tok_decode(&t, ID_PYTHON, buf, sizeof buf);
    assert(dn == 6 && memcmp(buf, "python", 6) == 0);
    dn = tok_decode(&t, ID_MATHIAS, buf, sizeof buf);
    assert(dn == 7 && memcmp(buf, "Mathias", 7) == 0);
    assert(tok_decode(&t, ID_THINK, buf, sizeof buf) == 0);
    assert(tok_decode(&t, ID_EOG_MERGE, buf, sizeof buf) == 0);

    // Encode parity against publisher LiquidAI/LFM2.5-350M@9e6c6ccf
    int32_t ids[16];
    assert(tok_encode(&t, "python", ids, 16, false, true) == 1 && ids[0] == ID_PYTHON);
    assert(tok_encode(&t, " python", ids, 16, false, true) == 2 && ids[0] == ID_G && ids[1] == ID_PYTHON);
    assert(tok_encode(&t, "pythonic", ids, 16, false, true) == 2 && ids[0] == ID_PYTHON && ids[1] == ID_IC);
    assert(tok_encode(&t, "cpython", ids, 16, false, true) == 2 && ids[0] == ID_C && ids[1] == ID_PYTHON);
    assert(tok_encode(&t, "Mathias", ids, 16, false, true) == 1 && ids[0] == ID_MATHIAS);
    assert(tok_encode(&t, " Mathias", ids, 16, false, true) == 2 && ids[0] == ID_G && ids[1] == ID_MATHIAS);
    (void)ID_GPYTHON; (void)ID_GMATHIAS;

    char line[256];
    tok_format_repair_line(&t, line, sizeof line);
    assert(strstr(line, "20 \"python\"") != NULL);
    assert(strstr(line, "28 \"Mathias\"") != NULL);
    assert(strstr(line, "RUNNER_TOK_REPAIR=0") != NULL);

    char rj[256] = "{\"backend\":\"cpu\"}";
    tok_route_append(rj, sizeof rj, &t);
    assert(strcmp(rj, "{\"backend\":\"cpu\",\"tok_repair\":[20,28]}") == 0);
    tokenizer_free(&t);

    // 2. Pinned OFF (opt-out / pre-fix --verify replay): stays CONTROL
    tok_repair_pin(0);
    assert(tokenizer_init(&t, &g));
    assert(t.n_repaired_ctrl_total == 0);
    assert(tok_is_control(&t, ID_PYTHON));
    assert(tok_is_control(&t, ID_MATHIAS));
    assert(tok_decode(&t, ID_PYTHON, buf, sizeof buf) == 0);
    assert(tok_decode(&t, ID_MATHIAS, buf, sizeof buf) == 0);
    strcpy(rj, "{\"backend\":\"cpu\"}");
    tok_route_append(rj, sizeof rj, &t);
    assert(strcmp(rj, "{\"backend\":\"cpu\"}") == 0);
    tokenizer_free(&t);

    tok_repair_pin(-1);
    gguf_close(&g);
    remove(path);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    test_special_matching_across_first_bytes();
    test_stops_follow_type_and_declaration();
    test_bos_default_follows_the_family();
    test_pre_names_choose_the_split();
    test_ignore_merges_follows_the_family();
    test_bpe_long_merge_key();

    for (size_t i = 0; i < sizeof(fixtures) / sizeof(*fixtures); i++) {
        current = fixtures[i];

        gguf_file g;
        if (!gguf_open(&g, current)) {
            fprintf(stderr, "cannot open fixture %s (run from the repo root; "
                            "regenerate with scripts/make-vocab-fixture.py)\n", current);
            return 1;
        }

        tokenizer t;
        if (!tokenizer_init(&t, &g)) {
            fprintf(stderr, "tokenizer_init failed on %s\n", current);
            return 1;
        }
        assert(t.model == TOK_SPM);
        assert(t.n_vocab == 32000);

        test_spm_merges_whole_words(&t);
        test_spm_merge_order_beats_position(&t);
        test_spm_byte_fallback(&t);
        test_special_token_needs_parse_special(&t);
        test_control_token_decodes_empty(&t);
        test_spm_roundtrip_adds_space_prefix(&t);

        tokenizer_free(&t);
        gguf_close(&g);
    }

    run_bpe_fixture("tests/fixtures/vocab-bpe-granite-docling.gguf",
                    TOK_PRE_GPT2, test_bpe_digit_run_gpt2);
    run_bpe_fixture("tests/fixtures/vocab-bpe-llama3.gguf",
                    TOK_PRE_LLAMA3, test_bpe_digit_grouping_llama3);
    run_bpe_fixture("tests/fixtures/vocab-bpe-gpt4o.gguf",
                    TOK_PRE_LLAMA4, test_bpe_digit_grouping_llama3);
    run_bpe_fixture("tests/fixtures/vocab-bpe-qwen2.gguf",
                    TOK_PRE_QWEN2, test_bpe_digit_grouping_qwen2);
    run_bpe_fixture("tests/fixtures/vocab-bpe-qwen35.gguf",
                    TOK_PRE_QWEN35, test_bpe_digit_grouping_qwen2);
    run_bpe_fixture("tests/fixtures/vocab-bpe-smollm.gguf",
                    TOK_PRE_SMOLLM, test_bpe_digit_grouping_qwen2);
    test_qwen2_trained_rules();

    run_bpe_spm_fixture("tests/fixtures/vocab-bpe-spm-gemma4.gguf");
    test_r45013_control_merge_repair();

    puts("tokenizer tests ok");
    return 0;
}
