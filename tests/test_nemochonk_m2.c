// Milestone 2 gate test: Tekken v15 / n4-v6 (`TOK_PRE_TEKKEN_NUM3`) BPE
// tokenizer right-aligned 3-digit `\p{N}` splitting, `TMPL_MISTRAL_V15`
// (`--reasoning-effort low|high|max` CLI + per-request JSON override, default
// `high`), `[THINK]`/`[/THINK]` reasoning split, truncation-safe structured
// `[TOOL_CALLS]name[ARGS]{...}` tool-call closure, Mistral sampler calibration
// (`temp = 1.0, top_p = 1.0, min_p = 0.005` applied prior to temperature
// scaling/renormalization), and byte/token-ID parity against external
// `tekken.json` + `tiktoken` reference vectors when passed on argv.
#include "test_stdout.h"
#include "compat.h"
#include "gguf.h"
#include "json.h"
#include "sample.h"
#include "schema.h"
#include "template.h"
#include "tokenizer.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *render_alloc_test(int tmpl, const chat_msg *msgs, int n_msgs,
                               bool add_assistant, int thinking,
                               const jv *tools, size_t cap0, render_state *st) {
    size_t cap = cap0 >= 256 ? cap0 : 256;
    for (;;) {
        char *buf = malloc(cap);
        if (!buf) return NULL;
        size_t n = render_messages_state(tmpl, msgs, n_msgs, add_assistant, thinking,
                                         tools, buf, cap, st);
        if (n == SIZE_MAX) { free(buf); return NULL; }
        if (n + 1 < cap) return buf;
        free(buf);
        cap *= 2;
    }
}

static char *read_file_all(const char *path, size_t *out_n) {
    FILE *f = plat_fopen(path, "rb");
    if (!f) return NULL;
    uint64_t sz = 0;
    if (!plat_file_size(f, &sz)) { fclose(f); return NULL; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[sz] = 0;
    if (out_n) *out_n = (size_t)sz;
    return buf;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t decode_hex(const char *hex, char *out) {
    size_t n = strlen(hex);
    assert((n & 1) == 0);
    for (size_t i = 0; i < n / 2; i++) {
        int hi = hex_val(hex[2 * i]);
        int lo = hex_val(hex[2 * i + 1]);
        assert(hi >= 0 && lo >= 0);
        out[i] = (char)((hi << 4) | lo);
    }
    out[n / 2] = 0;
    return n / 2;
}

// 1. Verify TMPL_MISTRAL_V15 detection, default "high" overriding third-party
//    "low" templates, --reasoning-effort {low|high|max}, per-request JSON
//    reasoning_effort, [THINK]...[/THINK], and truncation-safe tool closure.
static void test_template_and_tool_closure(void) {
    // Third-party template string that defaulted reasoning_effort to 'low':
    // mistral_variant detects [MODEL_SETTINGS] -> TMPL_MISTRAL_V15, and our
    // default renders "high".
    const char *third_party_jinja =
        "{%- if reasoning_effort is not defined %}{%- set reasoning_effort = 'low' %}{%- endif %}"
        "{{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' }}"
        "{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + reasoning_effort + '\"}[/MODEL_SETTINGS]' }}";
    int tmpl = template_detect(third_party_jinja, NULL);
    assert(tmpl == TMPL_MISTRAL_V15);
    assert(strcmp(template_name(tmpl), "mistral-v15") == 0);
    assert(template_from_name("mistral-v15") == TMPL_MISTRAL_V15);

    const char *to = NULL, *tc = NULL;
    assert(template_think_tags(TMPL_MISTRAL_V15, &to, &tc));
    assert(strcmp(to, "[THINK]") == 0 && strcmp(tc, "[/THINK]") == 0);

    bool native_proto = false;
    assert(strcmp(tool_protocol_name(TMPL_MISTRAL_V15, &native_proto), "mistral_args") == 0);
    assert(native_proto);

    // Default reasoning_effort is "high"
    template_set_default_reasoning_effort(MISTRAL_V15_EFFORT_HIGH);
    chat_msg umsg = { .role = "user", .content = "Solve x^2 = 144." };
    render_state rs;
    char *p_def = render_alloc_test(TMPL_MISTRAL_V15, &umsg, 1, true,
                                            THINK_DEFAULT, NULL, 256, &rs);
    assert(p_def != NULL);
    tok_strip_marks(p_def);
    assert(strcmp(p_def, "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Solve x^2 = 144.[/INST]") == 0);
    free(p_def);

    // CLI --reasoning-effort max sets the default when a request omits reasoning_effort,
    // while per-request JSON "reasoning_effort": "low" or "high" overrides it.
    template_set_default_reasoning_effort(MISTRAL_V15_EFFORT_MAX);
    const char *why = NULL;
    jv *req_empty = json_parse("{}", 2);
    assert(req_template_effort(TMPL_MISTRAL_V15, req_empty, &why) == MISTRAL_V15_EFFORT_MAX);
    assert(why == NULL);
    jv_free(req_empty);

    const char *levels[3] = { "low", "high", "max" };
    for (int i = 0; i < 3; i++) {
        char jsrc[128];
        snprintf(jsrc, sizeof jsrc, "{\"reasoning_effort\":\"%s\"}", levels[i]);
        jv *req = json_parse(jsrc, strlen(jsrc));
        int eff = req_template_effort(TMPL_MISTRAL_V15, req, &why);
        assert(eff >= 0 && why == NULL);
        char *pr = render_alloc_test(TMPL_MISTRAL_V15, &umsg, 1, true,
                                             THINK_DEFAULT | eff, NULL, 256, &rs);
        assert(pr != NULL);
        tok_strip_marks(pr);
        char want[256];
        snprintf(want, sizeof want,
                 "[MODEL_SETTINGS]{\"reasoning_effort\": \"%s\"}[/MODEL_SETTINGS][INST]Solve x^2 = 144.[/INST]",
                 levels[i]);
        assert(strcmp(pr, want) == 0);
        free(pr);
        jv_free(req);
    }

    // Invalid reasoning_effort must be refused cleanly with reason
    jv *req_bad = json_parse("{\"reasoning_effort\":\"medium\"}", 29);
    assert(req_template_effort(TMPL_MISTRAL_V15, req_bad, &why) == -1);
    assert(why && strstr(why, "low, high, max") != NULL);
    jv_free(req_bad);

    // Restore default "high"
    template_set_default_reasoning_effort(MISTRAL_V15_EFFORT_HIGH);

    // Truncation-safe structured tool-call closure under TP_MISTRAL_SYS:
    // compile tool schema, feed a mid-string truncated call `[TOOL_CALLS]lookup[ARGS]{"key":"ca`,
    // close via sval_close_alloc, and map to structured OpenAI tool_calls JSON!
    const char *tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"description\":\"Find\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"key\":{\"type\":\"string\"}},"
        "\"required\":[\"key\"]}}}]";
    jv *tools = json_parse(tools_json, strlen(tools_json));
    assert(tools != NULL);
    jv *choice = json_parse("\"required\"", 10);
    tool_envelope env = {0};
    char err[256] = "";
    assert(tool_envelope_build(tools, choice, NULL, &env, err, sizeof err) == TOOL_ENVELOPE_READY);
    bool skip_gen = false;
    assert(tool_decl_native(TMPL_MISTRAL_V15, true, true, tools, &env, &skip_gen) == tools);
    assert(skip_gen && env.proto == TP_MISTRAL_SYS);

    snode *sch = schema_compile_msys_turn(tools, false, NULL, NULL, false, err, sizeof err);
    assert(sch != NULL);
    sval sv;
    sval_init(&sv, sch);
    const char *partial = "[TOOL_CALLS]lookup[ARGS]{\"key\":\"ca";
    assert(sval_feed(&sv, partial, (int)strlen(partial)));
    assert(!sv.done);
    int close_len = 0;
    char *tail = sval_close_alloc(&sv, &close_len, SVAL_CLOSE_MAX);
    assert(tail != NULL && close_len > 0);
    sbuf doc = {0}, content = {0}, tc_out = {0};
    sb_put(&doc, partial, strlen(partial));
    sb_put(&doc, tail, (size_t)close_len);
    free(tail);
    assert(tool_envelope_map(&env, doc.s, doc.n, &content, &tc_out) == 1);
    jv *call_obj = json_parse(tc_out.s, tc_out.n);
    assert(call_obj != NULL);
    jv *fn_obj = jv_get(call_obj, "function");
    assert(fn_obj && strcmp(jv_str(jv_get(fn_obj, "name"), ""), "lookup") == 0);
    assert(strcmp(jv_str(jv_get(fn_obj, "arguments"), ""), "{\"key\":\"ca\"}") == 0);
    jv_free(call_obj);
    free(doc.s);
    free(content.s);
    free(tc_out.s);
    schema_free(sch);
    tool_envelope_free(&env);
    jv_free(choice);
    jv_free(tools);
}

// 2. Verify Mistral sampler calibration (`temp = 1.0, top_p = 1.0, min_p = 0.005`)
//    and pre-temperature `min_p` evaluation order across head, full, and constrained paths.
static bool allow_all_filter(void *ud, int tok) { (void)ud; (void)tok; return true; }

static void test_sampler_order_and_preset(void) {
    const sampler_preset *p = sampler_preset_for("nemochonk", "NemoChonk-Nano-95B-A7B-Preview", -1);
    assert(strcmp(p->name, "nemochonk") == 0);
    assert(fabsf(p->temp - 1.0f) < 1e-6f);
    assert(fabsf(p->top_p - 1.0f) < 1e-6f);
    assert(fabsf(p->min_p - 0.005f) < 1e-6f);
    assert(fabsf(p->repeat_penalty - 1.0f) < 1e-6f);
    assert(p->top_k == 0);

    // Template override also selects nemochonk preset
    assert(strcmp(sampler_preset_for("llama", "custom", TMPL_MISTRAL_V15)->name, "nemochonk") == 0);

    sampler s = {0};
    sampler_override none = {0};
    sampler_resolve(&s, "nemochonk", "NemoChonk", TMPL_MISTRAL_V15, &none);
    assert(s.min_p_before_temp);

    // Pre-temperature min_p order proof on an 8192-vocab distribution (exercises head fast path >= 4096):
    // Token 0: z_0 = 10.0
    // Token 1: z_1 = 10.0 + log(0.004) ~= 4.4785 -> raw ratio exp(z_1 - z_0) = 0.004 < 0.005!
    //   At temp = 2.0, post-temp ratio would be exp((z_1 - z_0)/2) = sqrt(0.004) = 0.0632 > 0.005!
    //   Because min_p = 0.005 applies PRIOR to temperature scaling, token 1 MUST be excluded (0 hits)!
    enum { V = 8192 };
    float *logits = malloc(sizeof(float) * V);
    float *work = malloc(sizeof(float) * V);
    assert(logits && work);
    for (int i = 0; i < V; i++) logits[i] = -50.0f;
    logits[0] = 10.0f;
    logits[1] = 10.0f + logf(0.004f);

    sampler hi_t = s;
    hi_t.temp = 2.0f;
    hi_t.rng = sampler_seed_state(42);
    for (int trial = 0; trial < 300; trial++) {
        memcpy(work, logits, sizeof(float) * V);
        assert(sample_pick(&hi_t, work, V, NULL, NULL) == 0);
        memcpy(work, logits, sizeof(float) * V);
        assert(sample_pick(&hi_t, work, V, allow_all_filter, NULL) == 0);
    }

    // Conversely:
    // Token 2: z_2 = 10.0 + log(0.02) ~= 6.088 -> raw ratio exp(z_2 - z_0) = 0.02 >= 0.005!
    //   At temp = 0.5, post-temp ratio is exp((z_2 - z_0)/0.5) = 0.02^2 = 0.0004 < 0.005!
    //   Post-temp min_p would wrongly drop token 2; pre-temp min_p MUST keep token 2 in the pool
    //   (selected whenever roulette r >= 1 / (1 + 0.0004) = 0.9996, e.g. across 20,000 draws)!
    logits[1] = -50.0f;
    logits[2] = 10.0f + logf(0.02f);
    sampler lo_t = s;
    lo_t.temp = 0.5f;
    lo_t.rng = sampler_seed_state(1234567);
    int hits_2 = 0;
    for (int trial = 0; trial < 25000; trial++) {
        memcpy(work, logits, sizeof(float) * V);
        if (sample_pick(&lo_t, work, V, NULL, NULL) == 2) hits_2++;
    }
    assert(hits_2 >= 3); // expected ~10 hits; post-temp min_p would give strictly 0!

    free(logits);
    free(work);
}

// 3. Synthetic BPE tokenizer unit test for `TOK_PRE_TEKKEN_NUM3` right-aligned 3-digit splits
static void gw_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void gw_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void gw_str(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    gw_u64(f, n);
    fwrite(s, 1, (size_t)n, f);
}

static void test_synthetic_tekken_num3_tokenizer(void) {
    char tmpl[] = "/tmp/test-nemochonk-tok-XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);
    FILE *f = fdopen(fd, "wb");
    assert(f);

    // Minimal GGUF v3 header with tokenizer.ggml.pre = "tekken-num3" and 3-digit merges
    const char *toks[] = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "12", "23", "34", "45", "56", "123", "234", "345", "456",
        "<", "s", ">", "[", "/", "I", "N", "S", "T", "H", "K", "]"
    };
    const int32_t ttypes[] = {
        3, 3, 3, 3, 3, 4, 4,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };
    const char *merges[] = {
        "1 2", "2 3", "3 4", "4 5", "5 6",
        "12 3", "23 4", "34 5", "45 6"
    };
    const uint64_t n_toks = sizeof toks / sizeof toks[0];
    const uint64_t n_merges = sizeof merges / sizeof merges[0];

    gw_u32(f, 0x46554747u);
    gw_u32(f, 3u);
    gw_u64(f, 1ULL); // 1 dummy tensor
    gw_u64(f, 8ULL); // 8 KVs

    gw_str(f, "general.architecture"); gw_u32(f, GGUF_T_STR); gw_str(f, "nemochonk");
    gw_str(f, "tokenizer.ggml.model"); gw_u32(f, GGUF_T_STR); gw_str(f, "gpt2");
    gw_str(f, "tokenizer.ggml.pre");   gw_u32(f, GGUF_T_STR); gw_str(f, "tekken-num3");
    gw_str(f, "tokenizer.ggml.tokens"); gw_u32(f, GGUF_T_ARR); gw_u32(f, GGUF_T_STR); gw_u64(f, n_toks);
    for (uint64_t i = 0; i < n_toks; i++) gw_str(f, toks[i]);
    gw_str(f, "tokenizer.ggml.token_type"); gw_u32(f, GGUF_T_ARR); gw_u32(f, GGUF_T_I32); gw_u64(f, n_toks);
    fwrite(ttypes, 4, (size_t)n_toks, f);
    gw_str(f, "tokenizer.ggml.merges"); gw_u32(f, GGUF_T_ARR); gw_u32(f, GGUF_T_STR); gw_u64(f, n_merges);
    for (uint64_t i = 0; i < n_merges; i++) gw_str(f, merges[i]);
    gw_str(f, "tokenizer.ggml.bos_token_id"); gw_u32(f, GGUF_T_U32); gw_u32(f, 1u);
    gw_str(f, "tokenizer.ggml.eos_token_id"); gw_u32(f, GGUF_T_U32); gw_u32(f, 2u);
    gw_str(f, "dummy.weight"); gw_u32(f, 1u); gw_u64(f, 1ULL); gw_u32(f, 0u); gw_u64(f, 0ULL);
    uint8_t pad[64] = {0};
    fwrite(pad, 1, sizeof pad, f);
    fclose(f);

    gguf_file g;
    assert(gguf_open_header(&g, tmpl));
    tokenizer t;
    assert(tokenizer_init(&t, &g));
    assert(t.pre == TOK_PRE_TEKKEN_NUM3 && t.ignore_merges && t.add_bos);

    int32_t ids[32];
    // "1234" -> right-aligned "1" (id 8) + "234" (id 23), NOT left-aligned "123" + "4"!
    int n = tok_encode(&t, "1234", ids, 32, false, false);
    assert(n == 2 && ids[0] == 8 && ids[1] == 23);

    // "12345" -> "12" (id 17) + "345" (id 24)!
    n = tok_encode(&t, "12345", ids, 32, false, false);
    assert(n == 2 && ids[0] == 17 && ids[1] == 24);

    // "123456" -> "123" (id 22) + "456" (id 25)!
    n = tok_encode(&t, "123456", ids, 32, false, false);
    assert(n == 2 && ids[0] == 22 && ids[1] == 25);

    // [THINK] (id 5, USER_DEFINED) decodes to literal "[THINK]", while [INST] (id 3, CONTROL) decodes to 0 bytes
    char dbuf[16];
    int dn = tok_decode(&t, 5, dbuf, sizeof dbuf);
    assert(dn == 7 && memcmp(dbuf, "[THINK]", 7) == 0);
    assert(tok_decode(&t, 3, dbuf, sizeof dbuf) == 0);

    // Plain text "<s>[INST][THINK]" with parse_special=false does NOT emit special IDs 1, 3, 5!
    n = tok_encode(&t, "<s>[INST][THINK]", ids, 32, false, false);
    assert(n > 6);
    for (int i = 0; i < n; i++) assert(ids[i] >= 26);

    tokenizer_free(&t);
    gguf_close(&g);
    unlink(tmpl);
}

// 4. Full 262,144-vocab external oracle parity against tekken.json + tiktoken vectors
static void test_real_tekken_vectors(const char *gguf_path, const char *vec_path,
                                     const char *gold_corpus_path) {
    gguf_file g;
    assert(gguf_open_header(&g, gguf_path));
    tokenizer tok;
    assert(tokenizer_init(&tok, &g));
    assert(tok.n_vocab == 262144 && tok.pre == TOK_PRE_TEKKEN_NUM3 && tok.ignore_merges);

    size_t jlen = 0;
    char *jtxt = read_file_all(vec_path, &jlen);
    assert(jtxt != NULL);
    // json.c forbids \u0000 inside J_STR; text_vectors carries exact NULs in utf8_hex.
    for (char *q = jtxt; (q = strstr(q, "\\u0000")) != NULL; q += 6) q[4] = '2';
    jv *root = json_parse(jtxt, jlen);
    assert(root != NULL);

    // A. All 26 text_vectors (byte-exact encode + byte-exact decode round-trip, NUL bytes included)
    jv *tvs = jv_get(root, "text_vectors");
    assert(tvs && tvs->type == J_ARR && tvs->n >= 26);
    for (int i = 0; i < tvs->n; i++) {
        jv *item = tvs->items[i];
        const char *name = jv_str(jv_get(item, "name"), "");
        const char *hex  = jv_str(jv_get(item, "utf8_hex"), "");
        jv *want_ids = jv_get(item, "ids");
        assert(want_ids && want_ids->type == J_ARR);

        char *raw = malloc(strlen(hex) / 2 + 1);
        assert(raw);
        size_t raw_n = decode_hex(hex, raw);

        int32_t got[512];
        int ng = tok_encode_n(&tok, raw, raw_n, got, 512, false, false);
        if (ng != want_ids->n) {
            fprintf(stderr, "FAIL text_vector '%s': got %d ids, expected %d\n", name, ng, want_ids->n);
        }
        assert(ng == want_ids->n);
        char *dec = malloc(raw_n + 64);
        assert(dec);
        size_t dec_n = 0;
        for (int k = 0; k < ng; k++) {
            int want = (int)jv_num(want_ids->items[k], -1);
            if (got[k] != want) {
                fprintf(stderr, "FAIL text_vector '%s' at idx %d: got %d, want %d\n",
                        name, k, got[k], want);
            }
            assert(got[k] == want);
            char piece[128];
            int pn = tok_decode(&tok, got[k], piece, sizeof piece);
            assert(pn >= 0 && dec_n + (size_t)pn <= raw_n + 64);
            memcpy(dec + dec_n, piece, (size_t)pn);
            dec_n += (size_t)pn;
        }
        assert(dec_n == raw_n && memcmp(dec, raw, raw_n) == 0);
        free(dec);
        free(raw);
    }

    // B. All 13 chat_vectors across low, high, max + tool calls + thinking chunks
    template_set_default_reasoning_effort(MISTRAL_V15_EFFORT_HIGH);
    jv *cvs = jv_get(root, "chat_vectors");
    assert(cvs && cvs->type == J_ARR && cvs->n >= 13);
    for (int i = 0; i < cvs->n; i++) {
        jv *item = cvs->items[i];
        const char *name = jv_str(jv_get(item, "name"), "");
        const char *want_rendered = jv_str(jv_get(item, "rendered"), "");
        jv *msgs = jv_get(item, "messages");
        jv *tools = jv_get(item, "tools");
        jv *want_ids = jv_get(item, "ids");
        assert(msgs && msgs->type == J_ARR && want_ids && want_ids->type == J_ARR);

        const char *why = NULL;
        int eff = req_template_effort(TMPL_MISTRAL_V15, item, &why);
        assert(eff >= 0 && why == NULL);

        chat_msg *cm = calloc((size_t)msgs->n, sizeof(*cm));
        assert(cm);
        for (int m = 0; m < msgs->n; m++) {
            cm[m].role = jv_str(jv_get(msgs->items[m], "role"), "user");
            cm[m].content = "";
            cm[m].source = msgs->items[m];
        }
        render_state rs;
        const jv *t_arg = (tools && tools->type == J_ARR && tools->n > 0) ? tools : NULL;
        char *marked = render_alloc_test(TMPL_MISTRAL_V15, cm, msgs->n, true,
                                                 THINK_DEFAULT | eff, t_arg, 2048, &rs);
        assert(marked != NULL);

        int32_t *got = NULL;
        int ng = tok_encode_fit(&tok, marked, true, TOK_PROMPT, 0, &got);
        assert(ng >= 0 && got != NULL);

        // Check rendered string (with leading <s> BOS prepended by tokenizer)
        tok_strip_marks(marked);
        char *full_rendered = malloc(strlen(marked) + 8);
        assert(full_rendered);
        sprintf(full_rendered, "<s>%s", marked);
        if (strcmp(full_rendered, want_rendered) != 0) {
            fprintf(stderr, "FAIL chat_vector '%s' rendered string:\n  got : %s\n  want: %s\n",
                    name, full_rendered, want_rendered);
        }
        assert(strcmp(full_rendered, want_rendered) == 0);

        if (ng != want_ids->n) {
            fprintf(stderr, "FAIL chat_vector '%s': got %d ids, want %d\n", name, ng, want_ids->n);
        }
        assert(ng == want_ids->n);
        for (int k = 0; k < ng; k++) {
            int want = (int)jv_num(want_ids->items[k], -1);
            if (got[k] != want) {
                fprintf(stderr, "FAIL chat_vector '%s' at idx %d: got %d, want %d\n",
                        name, k, got[k], want);
            }
            assert(got[k] == want);
        }

        free(full_rendered);
        free(got);
        free(marked);
        free(cm);
    }

    // C. Verify gold-corpus-2k.txt prefix matches [1, 19089, 1263, 21867, 1044, 41017]
    if (gold_corpus_path && plat_file_readable(gold_corpus_path)) {
        size_t glen = 0;
        char *gtxt = read_file_all(gold_corpus_path, &glen);
        assert(gtxt != NULL);
        int32_t gids[32];
        int gn = tok_encode_n(&tok, gtxt, glen < 256 ? glen : 256, gids, 32, true, false);
        assert(gn >= 6);
        const int32_t want_prefix[6] = { 1, 19089, 1263, 21867, 1044, 41017 };
        for (int k = 0; k < 6; k++) assert(gids[k] == want_prefix[k]);
        free(gtxt);
    }

    printf("test-nemochonk-m2: verified %d text_vectors + %d chat_vectors byte-for-byte against tiktoken oracle\n",
           tvs->n, cvs->n);
    jv_free(root);
    free(jtxt);
    tokenizer_free(&tok);
    gguf_close(&g);
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    test_template_and_tool_closure();
    test_sampler_order_and_preset();
    test_synthetic_tekken_num3_tokenizer();
    if (argc >= 3) {
        test_real_tekken_vectors(argv[1], argv[2], argc >= 4 ? argv[3] : "tests/fixtures/gold-corpus-2k.txt");
    }
    printf("test-nemochonk-m2: PASS (tekken-num3 BPE, mistral-v15 low/high/max + tool closure, pre-temp min_p sampler)\n");
    return 0;
}
