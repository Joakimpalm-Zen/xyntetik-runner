#include "derive_task.h"
#include "compat.h"
#include "engine.h"
#include "gpu.h"
#include "envelope.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INSTRUMENT "raw-greedy-one-v1"
#define SPACE " \t\r\n\v\f"

struct derive_task {
    jv *doc, *items, *choices;
    char sha[65], binary_sha[65], key[65];
    char parent_sha[65], tokens_sha[65];
    const char *previous;
    char *results;
    int context;
    model_params params;
};

void derive_task_free(derive_task *t) {
    if (!t) return;
    free(t->results);
    jv_free(t->doc);
    free(t);
}

static bool label(const char *s) {
    return s && *s && strlen(s) <= 80 &&
           strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") == strlen(s);
}

static bool listed(const jv *choices, int n, const char *s) {
    for (int i = 0; i < n; i++)
        if (!strcmp(jv_str(choices->items[i], ""), s)) return true;
    return false;
}

derive_task *derive_task_open(const char *path, int ctx, int threads) {
    derive_task *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    size_t n = 0;
    char *text = plat_read_file(path, 16u << 20, &n);
    if (!text) goto bad;
    envelope_data_sha256(text, n, t->sha);
    t->doc = json_parse(text, n);
    free(text);
    t->choices = jv_get(t->doc, "choices");
    t->items = jv_get(t->doc, "items");
    if (!label(jv_str(jv_get(t->doc, "task"), NULL)) || !label(jv_str(jv_get(t->doc, "version"), NULL)) ||
        !t->choices || t->choices->type != J_ARR || t->choices->n < 2 || t->choices->n > 256 ||
        !t->items || t->items->type != J_ARR || !t->items->n || t->items->n > 65536) goto bad;
    for (int i = 0; i < t->choices->n; i++) {
        const char *s = jv_str(t->choices->items[i], "");
        if (!*s || strpbrk(s, SPACE) || listed(t->choices, i, s)) goto bad;
    }
    for (int i = 0; i < t->items->n; i++) {
        jv *item = t->items->items[i];
        if (!*jv_str(jv_get(item, "prompt"), "") ||
            !listed(t->choices, t->choices->n, jv_str(jv_get(item, "answer"), ""))) goto bad;
    }
    t->params.gpu_mode = GPU_OFF;
    t->params.n_ctx = ctx;
    t->params.n_batch = 256;
    t->params.n_threads = threads;
    return t;
bad:
    fprintf(stderr, "error: --task needs a readable JSON task, version, distinct choices and complete prompt/answer items\n");
    derive_task_free(t);
    return NULL;
}

static int capture(void *ud, const char *bytes, int n) {
    sbuf *b = ud;
    sb_put(b, bytes, (size_t)n);
    return b->failed;
}

typedef struct { model_t m; tokenizer tok; engine e; sampler smp; } task_slot;

// One byte per item, in the order covered by the task digest. A stop, an
// empty piece or an out-of-alphabet token is invalid and counts as wrong.
static bool item_result(derive_task *t, task_slot *s, jv *item, sbuf *hashes, char *result) {
    int32_t *ids = NULL;
    int n = tok_encode_fit(&s->tok, jv_str(jv_get(item, "prompt"), ""), true, TOK_RAW, 0, &ids);
    if (n <= 0 || n >= s->m.n_ctx) { free(ids); return false; }
    uint8_t hash[32];
    envelope_data_sha256_raw(ids, (size_t)n * sizeof *ids, hash);
    sb_put(hashes, (const char *)hash, sizeof hash);
    if (!result) { free(ids); return !hashes->failed; }
    engine_reset(&s->e);
    float *logits = engine_feed(&s->e, ids, n);
    free(ids);
    if (!logits) return false;
    sbuf b = {0};
    engine_generate(&s->e, logits, 1, capture, &b, NULL);
    sb_put(&b, "", 1);
    bool ok = !s->e.oom && !s->e.fwd_failed && !b.failed;
    *result = '-';
    if (ok && strlen(b.s) == b.n - 1) {
        char *val = b.s + strspn(b.s, SPACE);
        size_t end = strlen(val);
        while (end && strchr(SPACE, val[end - 1])) val[--end] = 0;
        if (listed(t->choices, t->choices->n, val))
            *result = !strcmp(val, jv_str(jv_get(item, "answer"), "")) ? '1' : '0';
    }
    free(b.s);
    return ok;
}

// Bind the entire ordered task (including choices and answers), model, exact
// executable and arithmetic. Even on reuse, open the parent to check its route.
static void cache_key(derive_task *t, const model_t *m) {
    char text[512];
    int n = snprintf(text, sizeof text, INSTRUMENT "/%s/%s/%s/%s/%d/%d/%d/%016llx",
                     t->sha, t->binary_sha, t->parent_sha, t->tokens_sha, m->n_ctx, m->n_batch,
                     t->params.n_threads, (unsigned long long)model_route_hash(m));
    envelope_data_sha256(text, (size_t)n, t->key);
}

static bool reuse(derive_task *t, char *results) {
    size_t bytes = 0;
    char *text = plat_read_file(t->previous, 64u << 20, &bytes);
    jv *rec = text ? json_parse(text, bytes) : NULL;
    free(text);
    jv *old = jv_get(rec, "task");
    const char *s = jv_str(jv_get(old, "parent_results"), "");
    size_t n = (size_t)t->items->n;
    char sha[65];
    envelope_data_sha256(s, strlen(s), sha);
    bool ok = !strcmp(jv_str(jv_get(rec, "schema_version"), ""), "xyntetik.runner.derive.v1") &&
              !strcmp(jv_str(jv_get(old, "instrument"), ""), INSTRUMENT) &&
              !strcmp(jv_str(jv_get(old, "sha256"), ""), t->sha) &&
              !strcmp(jv_str(jv_get(old, "prompt_tokens_sha256"), ""), t->tokens_sha) &&
              !strcmp(jv_str(jv_get(old, "binary_sha256"), ""), t->binary_sha) &&
              jv_num(jv_get(old, "context"), -1) == t->context &&
              jv_num(jv_get(old, "threads"), -1) == t->params.n_threads &&
              !strcmp(jv_str(jv_get(old, "parent_key"), ""), t->key) &&
              !strcmp(jv_str(jv_get(old, "parent_results_sha256"), ""), sha) &&
              jv_num(jv_get(old, "items"), 0) == n && strlen(s) == n && strspn(s, "01-") == n;
    if (ok) memcpy(results, s, n);
    else fprintf(stderr, "error: --task-parent needs matching parent, task, instrument and complete results\n");
    jv_free(rec);
    return ok;
}

static bool run_side(derive_task *t, const char *path, char *results, bool parent) {
    task_slot *s = calloc(1, sizeof *s);
    if (!s) return false;
    bool loaded = model_load(&s->m, path, &t->params);
    bool ok = loaded && tokenizer_init(&s->tok, &s->m.gf);
    if (!ok) fprintf(stderr, "error: --task cannot load model and tokenizer for %s\n", path);
    if (ok) {
        bool cached = parent && t->previous;
        if (parent) t->context = s->m.n_ctx;
        s->smp.repeat_penalty = 1;
        s->smp.rng = 1;
        ok = t->context == s->m.n_ctx && (cached || engine_init(&s->e, &s->m, &s->tok, &s->smp));
        if (!ok) fprintf(stderr, "error: --task cannot initialize the same context on both sides\n");
        sbuf hashes = {0};
        for (int i = 0; ok && i < t->items->n; i++) {
            ok = item_result(t, s, t->items->items[i], &hashes, cached ? NULL : results + i);
            if (!ok) fprintf(stderr, "error: --task item %d failed or exceeded context %d\n", i + 1, s->m.n_ctx);
        }
        ok = ok && !hashes.failed;
        if (ok) {
            char digest[65];
            envelope_data_sha256(hashes.s, hashes.n, digest);
            if (parent) {
                memcpy(t->tokens_sha, digest, sizeof digest);
                cache_key(t, &s->m);
                if (cached) ok = reuse(t, results);
            } else if (strcmp(digest, t->tokens_sha)) {
                fprintf(stderr, "error: --task prompt token ids differ between the parent and output\n");
                ok = false;
            }
        }
        free(hashes.s);
        engine_release(&s->e);
        tokenizer_free(&s->tok);
    }
    if (loaded) model_free(&s->m);
    free(s);
    return ok;
}

bool derive_task_parent(derive_task *t, const char *parent, const char *binary,
                        const sbuf *identity, const char *previous) {
    if (!envelope_file_sha256(binary, t->binary_sha)) return false;
    envelope_data_sha256(identity->s, identity->n, t->parent_sha);
    t->previous = previous;
    t->results = calloc((size_t)t->items->n + 1, 1);
    return t->results && run_side(t, parent, t->results, true);
}

bool derive_task_write(derive_task *t, const char *file, sbuf *out) {
    int n = t->items->n;
    char *a = t->results, *b = calloc((size_t)n + 1, 1);
    bool ok = b && run_side(t, file, b, false);
    if (ok) {
        int lost = 0, gained = 0, both = 0, av = 0, bv = 0;
        for (int i = 0; i < n; i++) {
            av += a[i] != '-';
            bv += b[i] != '-';
            both += a[i] == '1' && b[i] == '1';
            lost += a[i] == '1' && b[i] != '1';
            gained += a[i] != '1' && b[i] == '1';
        }
        sb_lit(out, ",\"task\":{\"task\":"); sb_str(out, jv_str(jv_get(t->doc, "task"), ""));
        sb_lit(out, ",\"version\":"); sb_str(out, jv_str(jv_get(t->doc, "version"), ""));
        char sha[65];
        envelope_data_sha256(a, (size_t)n, sha);
        sb_fmt(out, ",\"prompt_tokens_sha256\":\"%s\"", t->tokens_sha);
        sb_fmt(out, ",\"binary_sha256\":\"%s\",\"parent_key\":\"%s\",\"parent_cached\":%s,"
               "\"parent_results_sha256\":\"%s\"", t->binary_sha, t->key, t->previous ? "true" : "false", sha);
        sb_fmt(out, ",\"sha256\":\"%s\",\"instrument\":\"" INSTRUMENT "\",\"backend\":\"cpu\","
               "\"context\":%d,\"threads\":%d,\"items\":%d,\"parent_valid\":%d,\"file_valid\":%d,"
               "\"parent_results\":\"%s\",\"file_results\":\"%s\","
               "\"lost\":%d,\"gained\":%d,\"both_correct\":%d,\"both_wrong\":%d}",
               t->sha, t->context, t->params.n_threads, n, av, bv, a, b,
               lost, gained, both, n - both - lost - gained);
    }
    free(b);
    return ok && !out->failed;
}
