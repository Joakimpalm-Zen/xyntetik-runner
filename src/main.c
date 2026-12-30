// runner — CLI: one-shot completion, interactive chat, and server launcher.
#include "completion.h"
#include "micro_sched.h"   // R3.72: a tiled turn's decode schedule
#include "decide.h"
#include "clef.h"
#include "inkling2_model.h"
#include "fpclass.h"
#include "dpo.h"
#include "hfhub.h"
#include "runner.h"

#include "compat.h"
#include "json.h"
#include "fitjson.h"
#include "envelope.h"
#include "lineage.h"
#include "train_record.h"
#include "train_lr.h"
#include "oms.h"
#include "server.h"
#include "provenance.h"
#include "bundle.h"
#include "receipts.h"
#include "watermark.h"
#include "kvsnap.h"
#include "session.h"
#include "build_arch.h"
#include "npy.h"
#include "ref_logits.h"
// for render_prompt_alloc: chat mode renders the same prompts the chat route
// does, so it uses the same measured-size renderer rather than a second one
#include "api.h"
#include "derive.h"
#include "nemochonk.h"
#include "nemochonk_model.h"
#include "kimi.h"
#include "kimi_model.h"
#include "vision.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include "pmath.h"
#include "model_roster.h"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <sys/stat.h>

// quantize_gguf is declared in runner.h

// ---------------------------------------------------------------- misc

// CLI flags share the one strict parser (compat.c) with the env overrides; the
// only difference is a hard exit on a bad flag versus a warn-and-default on a
// bad env var.
static long long int_arg(const char *opt, const char *s, long long min,
                         long long max) {
    long long v;
    if (!parse_i64(s, min, max, &v)) {
        fprintf(stderr, "error: %s expects an integer in [%lld, %lld]\n",
                opt, min, max);
        exit(1);
    }
    return v;
}

// Token/context counts accept human binary suffixes `<N>k` / `<N>K` (* 1024)
// and `<N>m` / `<N>M` (* 1048576), e.g. `-c 64k`, `-c 256k`, `-c 1m`.
static bool parse_tok_i64(const char *s, long long min, long long max, long long *out) {
    if (!s || !*s) return false;
    size_t n = strlen(s);
    char last = s[n - 1];
    long long mul = 1;
    char buf[64];
    if (n >= 2 && (last == 'k' || last == 'K' || last == 'm' || last == 'M')) {
        if (n >= sizeof buf) return false;
        memcpy(buf, s, n - 1);
        buf[n - 1] = 0;
        mul = (last == 'k' || last == 'K') ? 1024ll : 1048576ll;
        s = buf;
    }
    long long base = 0;
    if (!parse_i64(s, 0, LLONG_MAX / mul, &base)) {
        if (mul == 1 && min < 0) return parse_i64(s, min, max, out);
        return false;
    }
    long long v = base * mul;
    if (v < min || v > max) return false;
    *out = v;
    return true;
}

static long long tok_arg(const char *opt, const char *s, long long min,
                         long long max) {
    long long v;
    if (!parse_tok_i64(s, min, max, &v)) {
        fprintf(stderr, "error: %s expects an integer (or <N>k / <N>m) in [%lld, %lld]\n",
                opt, min, max);
        exit(1);
    }
    return v;
}

static uint64_t u64_arg(const char *opt, const char *s) {
    uint64_t v;
    if (!parse_u64(s, 0, UINT64_MAX, &v)) {
        fprintf(stderr, "error: %s expects an unsigned integer\n", opt);
        exit(1);
    }
    return v;
}

static double float_arg(const char *opt, const char *s, double min, double max) {
    double v;
    if (!parse_f64(s, min, max, &v)) {
        fprintf(stderr, "error: %s expects a finite number in [%g, %g]\n",
                opt, min, max);
        exit(1);
    }
    return v;
}

// Transcript fields cross an untrusted JSON boundary.  Keep their admission
// rules identical to the CLI's before narrowing a double to float/int: a
// matching public chain hash proves byte integrity, not that the author was
// Runner, and out-of-range floating-to-integer conversions are undefined C.
static bool record_num(jv *obj, const char *key, double min, double max,
                       double *out) {
    return train_record_num(obj, key, min, max, out);
}

static bool record_int(jv *obj, const char *key, int min, int max, int *out) {
    return train_record_int(obj, key, min, max, out);
}

static bool record_token(jv *v, int n_vocab, int32_t *out) {
    if (!v || v->type != J_NUM || !fp_isfinite(v->num) || v->num < 0 ||
        v->num >= n_vocab || v->num != trunc(v->num))
        return false;
    *out = (int32_t)v->num;
    return true;
}

static bool record_hex(jv *v, const char **out, size_t *out_n) {
    if (!v || v->type != J_STR) return false;
    size_t n = strlen(v->str);
    if (n % 2 != 0) return false;
    for (size_t i = 0; i < n; i++)
        if (hex_digit_value(v->str[i]) < 0) return false;
    *out = v->str;
    *out_n = n / 2;
    return true;
}

// The largest file the CLI reads whole (plat_read_file): a hostile or special
// file can be enormous, and the cap keeps the later size arithmetic well
// clear of overflow.
#define MAX_INPUT_FILE (256u * 1024u * 1024u)
// Seed bytes for --keygen: the OS generator, never the C library's.
// Build flavor: the portable bit-exact configuration (make T3=1) marks its
// receipts and its --version so a verifier can tell which binary wrote a
// record; the default build writes no flavor field at all.
#ifdef RUNNER_T3_BUILD
#define RUNNER_BUILD_FLAVOR "t3"
#define RUNNER_BUILD_FLAVOR_STR "t3"
#else
#define RUNNER_BUILD_FLAVOR NULL
#define RUNNER_BUILD_FLAVOR_STR ""
#endif

// Case-insensitive equality of two hex strings (a key pasted from another
// tool may be upper case; the runner writes lower case).
static bool hex_eq_nocase(const char *a, const char *b) {
    for (;; a++, b++) {
        int ca = (unsigned char)*a, cb = (unsigned char)*b;
        if (ca >= 'A' && ca <= 'F') ca += 'a' - 'A';
        if (cb >= 'A' && cb <= 'F') cb += 'a' - 'A';
        if (ca != cb) return false;
        if (!ca) return true;
    }
}

// The chain hash of a receipt on disk (its `chain.hash`), for linking the
// next receipt to it and for checking a link.
static bool receipt_chain_hash(const char *path, char out[65]);

// A JSON schema's identity in a record (R1.1.2): the sha256 of its compact
// JSON, key order kept -- what serve receipts record for a request's schema,
// so how the file is spelled (indentation, spacing) is not identity.
static bool schema_file_digest(const char *path, char hex[65]) {
    size_t n = 0;
    char *b = plat_read_file(path, MAX_INPUT_FILE, &n);
    if (!b) return false;
    jv *v = json_parse(b, n);
    free(b);
    if (!v) return false;
    sbuf d = {0};
    jv_dump(v, &d);
    jv_free(v);
    bool ok = !d.failed;
    if (ok) envelope_data_sha256(d.s, d.n, hex);
    free(d.s);
    return ok;
}

// R1.3: the CLI's image writer. The loop and the image are session.c's
// (shared with the server's /v1/runner/sessions); this adds the schema digest
// a --json-schema run carries and the line the CLI prints.
#define session_steps session_run
static bool session_image_out(const char *path, const engine *e,
                              const char *model_path, const float *logits,
                              int n_prompt, int max_new, bool json_mode,
                              bool ignore_eos, const char *schema_file) {
    char ssha[65] = "";
    if (schema_file && !schema_file_digest(schema_file, ssha)) {
        fprintf(stderr, "error: session: cannot read %s\n", schema_file);
        return false;
    }
    char sha[65];
    if (!session_image_write(path, e, model_path, NULL, NULL, logits, n_prompt,
                       max_new, json_mode, ignore_eos, ssha, sha))
        return false;
    fprintf(stderr, "session image -> %s (sha256 %s; %d tokens, %d of %d "
            "generated)\n", path, sha, e->pos, e->gen_count, max_new);
    return true;
}

// R1.8.2: score a token sequence against the key and print the verdict as
// one JSON object; exit 0 WATERMARKED, 2 NOT_DETECTED, 3 INSUFFICIENT.
static int wm_report(const wm_key *k, const int32_t *toks, int n, int start,
                     const char *source, const char *record_kid) {
    wm_score sc;
    wm_detect(k, toks, n, start, &sc);
    const char *v = wm_verdict(&sc);
    printf("{\"schema_version\":\"xyntetik.runner.watermark_detect.v1\","
           "\"key_id\":\"%s\",\"source\":\"%s\",", k->id, source);
    if (record_kid) {
        bool hex = strlen(record_kid) == 16;
        for (int i = 0; hex && i < 16; i++)
            hex = (record_kid[i] >= '0' && record_kid[i] <= '9') ||
                  (record_kid[i] >= 'a' && record_kid[i] <= 'f');
        printf("\"record_key_id\":\"%s\",", hex ? record_kid : "malformed");
    }
    printf("\"scheme\":\"%s\",\"layers\":%d,\"context\":%d,\"tokens\":%d,"
           "\"scored\":%d,\"g_ones\":%lld,\"g_n\":%lld,\"mean_g\":%.6f,"
           "\"z\":%.4f,\"p_value\":%.4g,\"verdict\":\"%s\"}\n",
           WM_SCHEME, WM_LAYERS, WM_CONTEXT, sc.tokens, sc.scored, sc.g_sum,
           sc.g_n, sc.mean, sc.z, sc.p_value, v);
    fprintf(stderr, "%s: z %.2f over %d scored of %d tokens (p %.3g)\n", v,
            sc.z, sc.scored, sc.tokens, sc.p_value);
    return !strcmp(v, "WATERMARKED") ? 0 : !strcmp(v, "NOT_DETECTED") ? 2 : 3;
}

// The token ids of a JSON array, each an int32 >= 0; NULL on anything else.
static int32_t *json_token_ids(jv *arr, int *n_out) {
    if (!arr || arr->type != J_ARR) return NULL;
    int32_t *t = malloc(sizeof *t * (size_t)(arr->n ? arr->n : 1));
    if (!t) return NULL;
    for (int i = 0; i < arr->n; i++) {
        double v = jv_num(arr->items[i], -1);
        if (!arr->items[i] || arr->items[i]->type != J_NUM || v < 0 ||
            v > INT32_MAX || v != (double)(int32_t)v) { free(t); return NULL; }
        t[i] = (int32_t)v;
    }
    *n_out = arr->n;
    return t;
}

// May this record replay under the constraints this verifier was given? What
// shaped its tokens beyond the sampler must be given again (a schema matched by
// digest), or the replay could only disagree; what a replay cannot rebuild, and a
// constraint the record does not name, is refused. False with `why` set.
static bool replay_constraints_ok(jv *rec, bool json_mode,
                                  const char *schema_file, bool ignore_eos,
                                  micro_sched **micro_out, char *why, size_t cap) {
    jv *route = jv_get(jv_get(rec, "profile"), "route");
    jv *micro = jv_get(route, "micro");
    const char *detail = jv_str(jv_get(route, "backend_detail"), "");
    if (micro || strstr(detail, " micro=tiles")) {
        // R3.72: the schedule a tiled turn records (micro_sched.h), read
        // before any model loads, each defect refused by name. A valid one
        // replays on a Metal build: each listed step decodes as column 0 of a
        // microbatch of its recorded width beside stand-ins (replay_micro_fwd).
        // That rests on two measured facts (R3.72's width and placement reads,
        // SmolLM2-1.7B Q8_0): a column's tiled result does not depend on the
        // width from 6 to 8, on its column, or on what the other columns hold.
        micro_sched *ms = malloc(sizeof *ms);
        char mwhy[200];
        if (!ms) {
            snprintf(why, cap, "tiled microbatch arithmetic: out of memory reading its decode schedule");
            return false;
        }
        if (!micro_sched_parse(route, MODEL_BATCH_MAX, ms, mwhy, (int)sizeof mwhy)) {
            snprintf(why, cap, "tiled microbatch arithmetic requires a recorded decode schedule: %s", mwhy);
            free(ms);
            return false;
        }
        if (!micro_sched_tiled_ok(ms, mwhy, (int)sizeof mwhy)) {
            snprintf(why, cap, "tiled microbatch arithmetic: %s", mwhy);
            free(ms);
            return false;
        }
#if !defined(RUNNER_GPU_METAL)
        snprintf(why, cap, "tiled microbatch arithmetic: the decode schedule is recorded (%d run%s) "
                 "and replays only on a Metal build, where the Apple GPU's tiles run; this build "
                 "has no Metal backend", ms->n, ms->n == 1 ? "" : "s");
        free(ms);
        return false;
#else
        const char *rback = jv_str(jv_get(route, "backend"), "");
        if (strcmp(rback, "metal")) {
            snprintf(why, cap, "tiled microbatch arithmetic: the record's backend is '%s', and the "
                     "tiles it names are the Apple GPU's", rback);
            free(ms);
            return false;
        }
        *micro_out = ms;   // the caller's from here, whatever the checks below say
#endif
    }
    jv *cons = jv_get(rec, "constraints");
    jv *serve = jv_get(rec, "serve");
    if (cons && cons->type != J_ARR) {
        snprintf(why, cap, "malformed constraints");
        return false;
    }
    if (serve) {
        // A served turn shaped by a JSON schema, JSON mode or ignore_eos replays
        // as a CLI record does (the server compiles response_format into the
        // same engine constraint); tool receipts carry declarations, choice and
        // grammar settings; stop sequences, a reasoning budget, the loop guard
        // and special_tokens' spelled control tokens replay as served. Refused
        // by name: the reasoning channel's own sampling and a scripted reply.
        // Older records name them only in shaped_by.
        jv *list = cons ? cons : jv_get(serve, "shaped_by");
        char names[256] = "";
        size_t k = 0;
        int n = 0, rebuilt = 0;
        for (int i = 0; list && list->type == J_ARR && i < list->n; i++) {
            jv *it = list->items[i];
            const char *kind = it && it->type == J_STR ? it->str
                             : jv_str(jv_get(it, "kind"), "?");
            if (cons && (!strcmp(kind, "json_schema") ||
                         !strcmp(kind, "json_mode") ||
                         !strcmp(kind, "ignore_eos") ||
                         !strcmp(kind, "stop") ||
                         !strcmp(kind, "tools") ||
                         !strcmp(kind, "reasoning_budget") ||
                         !strcmp(kind, "loop_guard") ||
                         !strcmp(kind, "special_tokens")))
                rebuilt++;
            int w = snprintf(names + k, sizeof names - k, "%s%s", n ? ", " : "", kind);
            if (w > 0 && (size_t)w < sizeof names - k) k += (size_t)w;
            n++;
        }
        if (n > rebuilt) {
            snprintf(why, cap, "the served output was shaped beyond the sampler "
                     "by %s, which a replay does not rebuild (a served JSON "
                     "schema, JSON mode, ignore_eos, stop sequence, reasoning "
                     "budget, loop guard, special_tokens or tool grammar does "
                     "replay), so a replay "
                     "could only disagree with the record", names);
            return false;
        }
    }
    bool rj = false, re = false;
    const char *rs = NULL;
    for (int i = 0; cons && i < cons->n; i++) {
        const char *kind = jv_str(jv_get(cons->items[i], "kind"), NULL);
        if (!kind) {
            snprintf(why, cap, "malformed constraints");
            return false;
        }
        if (!strcmp(kind, "json_mode")) rj = true;
        else if (!strcmp(kind, "ignore_eos")) re = true;
        else if (serve && (!strcmp(kind, "stop") || !strcmp(kind, "reasoning_budget") ||
                           !strcmp(kind, "loop_guard") || !strcmp(kind, "tools") ||
                           !strcmp(kind, "special_tokens")))
            continue;  // run_verify_replay
        else if (!strcmp(kind, "json_schema")) {
            rs = jv_str(jv_get(cons->items[i], "sha256"), "");
            if (strlen(rs) != 64) {
                snprintf(why, cap, "malformed json_schema constraint");
                return false;
            }
        } else {
            snprintf(why, cap, "the output was shaped beyond the sampler by %s, "
                     "which this build does not replay", kind);
            return false;
        }
    }
    if (rj != json_mode) {
        snprintf(why, cap, rj ? "the output was generated under --json "
                 "(constraint json_mode); verify with --json to replay it"
                 : "--json given, but the record's output was not generated "
                 "under it (no json_mode constraint)");
        return false;
    }
    if (re != ignore_eos) {
        snprintf(why, cap, re ? "the output was generated under --ignore-eos "
                 "(constraint ignore_eos); verify with --ignore-eos to replay it"
                 : "--ignore-eos given, but the record's output was not "
                 "generated under it (no ignore_eos constraint)");
        return false;
    }
    if (rs && !schema_file) {
        snprintf(why, cap, "the output was generated under a JSON schema "
                 "(constraint json_schema, sha256 %s); verify with "
                 "--json-schema naming that schema to replay it", rs);
        return false;
    }
    if (!rs && schema_file) {
        snprintf(why, cap, "--json-schema given, but the record's output was "
                 "not generated under a schema (no json_schema constraint)");
        return false;
    }
    if (rs) {
        char have[65];
        if (!schema_file_digest(schema_file, have)) {
            snprintf(why, cap, "cannot read --json-schema %s as JSON", schema_file);
            return false;
        }
        if (!hex_eq_nocase(have, rs)) {
            snprintf(why, cap, "--json-schema %s is a different schema (sha256 "
                     "%s) from the record's json_schema constraint (sha256 %s)",
                     schema_file, have, rs);
            return false;
        }
    }
    return true;
}

static bool receipt_chain_hash(const char *path, char out[65]) {
    size_t n = 0;
    char *buf = plat_read_file(path, MAX_INPUT_FILE, &n);
    if (!buf) return false;
    jv *j = json_parse(buf, n);
    free(buf);
    if (!j) return false;
    const char *h = jv_str(jv_get(jv_get(j, "chain"), "hash"), NULL);
    bool ok = h && strlen(h) == 64;
    if (ok) memcpy(out, h, 65);
    jv_free(j);
    return ok;
}

// Write a machine-readable record beside an artifact. The document is built
// through sbuf/sb_esc by the caller, so paths remain valid JSON on both POSIX
// (where quotes are legal filename bytes) and Windows (where separators are
// backslashes). The sidecar name is length-derived instead of living behind a
// fixed PATH_MAX-shaped buffer: an artifact we successfully wrote must not get
// a silently truncated or missing provenance filename.
static bool stage_record(const char *artifact, const char *suffix,
                         const char *kind, const sbuf *doc,
                         const char *sign_key,
                         char *tmp_out, size_t tmp_cap,
                         char *final_out, size_t final_cap) {
    size_t an = strlen(artifact), sn = strlen(suffix);
    if (doc->failed || an > SIZE_MAX - sn - 1 || an + sn >= final_cap ||
        an + sn + 64 > tmp_cap) {
        fprintf(stderr, "error: cannot build %s provenance record\n", kind);
        return false;
    }
    memcpy(final_out, artifact, an);
    memcpy(final_out + an, suffix, sn + 1);
    bool made = false;
    FILE *f = plat_fopen_partial(final_out, "partial", tmp_out, tmp_cap, &made);
    bool ok = f && fwrite(doc->s, 1, doc->n, f) == doc->n &&
              fflush(f) == 0 && !ferror(f);
    if (f && fclose(f) != 0) ok = false;
    if (ok && sign_key && !lineage_sign(tmp_out, sign_key)) {
        ok = false;
        fprintf(stderr, "error: cannot sign the %s record %s\n", kind, final_out);
    } else if (!ok) {
        fprintf(stderr, "error: cannot write %s provenance to %s\n",
                kind, final_out);
    }
    if (!ok) {
        if (made) plat_remove(tmp_out);
        tmp_out[0] = 0;
        final_out[0] = 0;
    }
    return ok;
}

// Write a step's provenance record and, when --sign-key was given, sign it in
// place before moving into view (R17.1): the lineage walker reads both.
static bool write_record(const char *artifact, const char *suffix,
                         const char *kind, const sbuf *doc, const char *sign_key) {
    char final_path[4096], tmp[4200];
    if (!stage_record(artifact, suffix, kind, doc, sign_key,
                      tmp, sizeof tmp, final_path, sizeof final_path))
        return false;
    bool ok = plat_replace_file(tmp, final_path);
    if (!ok) {
        plat_remove(tmp);
        fprintf(stderr, "error: cannot write %s provenance to %s\n", kind, final_path);
    } else {
        fprintf(stderr, "%s: provenance -> %s\n", kind, final_path);
    }
    return ok;
}

// first: the index of the example's first target token (the completion's
// first token; 1 for a text window, whose every transition is a target)
typedef struct { float *chw; int img_h, img_w; char rgba_sha256[65]; } train_mm_img;

typedef struct {
    int32_t *t;
    float *w;
    int n, first;
    train_mm_img *imgs;
    int n_imgs;
    runner_mm_turn *mm;
    bool mm_encoded;
} train_ex;

static void train_mm_imgs_free(train_mm_img *imgs, int n_imgs) {
    if (!imgs) return;
    for (int k = 0; k < n_imgs; k++) free(imgs[k].chw);
    free(imgs);
}

static void train_examples_free(train_ex *exs, int n_ex) {
    for (int i = 0; i < n_ex; i++) {
        free(exs[i].t);
        free(exs[i].w);
        train_mm_imgs_free(exs[i].imgs, exs[i].n_imgs);
        runner_mm_turn_free(exs[i].mm);
    }
    free(exs);
}

static bool train_line_blank(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s[i] != ' ' && s[i] != '\t' && s[i] != '\r') return false;
    return true;
}

static bool train_example_append(train_ex **exs, int *n_ex,
                                 int32_t *t, float *w, int n, int first,
                                 train_mm_img *imgs, int n_imgs,
                                 runner_mm_turn *mm) {
    if (*n_ex == INT_MAX) return false;
    size_t count = (size_t)*n_ex + 1;
    if (count > SIZE_MAX / sizeof(**exs)) return false;
    train_ex *grown = realloc(*exs, sizeof(**exs) * count);
    if (!grown) return false;
    *exs = grown;
    grown[(*n_ex)++] = (train_ex){ t, w, n, first, imgs, n_imgs, mm, false };
    return true;
}

// Parse the two documented training-data forms behind one ownership boundary. A
// JSONL example is tokenized in full before its length is compared with the
// training context, so an over-long completion is never silently shortened.
// The token that ends an assistant turn in the model's own template, or the
// declared EOS when the template has none (llama2, mistral, zephyr, granite,
// apertus, ornith, raw); -1 when even that is missing. It mirrors engine.c's
// stop strings, so a trained adapter ends its turn where serving stops.
static int train_eot_id(tokenizer *tok, int tmpl) {
    const char *s = NULL;
    switch (tmpl) {
    case TMPL_CHATML: case TMPL_TRINITY: case TMPL_CHATML_THINK: case TMPL_MELLUM: case TMPL_MINICPM5: case TMPL_MIMO: case TMPL_HERMES4: case TMPL_QWEN38: case TMPL_QWEN3_CODER: case TMPL_LFM2: case TMPL_LFM2_8B: case TMPL_LFM2_24B: case TMPL_KIMI: s = "<|im_end|>"; break;
    case TMPL_LLAMA3: s = "<|eot_id|>"; break;
    case TMPL_SPARK: case TMPL_SPARK25: s = "<｜end▁of▁sentence｜>"; break;
    case TMPL_K2H: s = "<|ifm|im_end|>"; break;
    case TMPL_GEMMA: s = "<end_of_turn>"; break;
    case TMPL_GEMMA4: case TMPL_GEMMA4_MAINLINE: case TMPL_GEMMA4_BOLT: s = "<turn|>"; break;
    case TMPL_MUSE: case TMPL_MUSE15: s = "<|eot|>"; break;
    case TMPL_PHI3: case TMPL_PHI4: s = "<|end|>"; break;
    case TMPL_HARMONY: s = "<|return|>"; break;
    case TMPL_INKLING2: s = "<|content_model_end_sampling|>"; break;
    case TMPL_KIMI_K3: s = "<|end_of_msg|>"; break;
    default: break;
    }
    int id = s ? tok_find(tok, s) : -1;
    return id >= 0 ? id : tok->eos_id;
}

// One DPO pair: the same prompt with two completions, tokenized, each with a
// transition mask that is 1 over its own completion and 0 over the shared
// prompt. Two token arrays rather than one shared prefix, because
// model_lora_backward_w teacher-forces from position 0 and owns the KV rows.
typedef struct { int32_t *tw, *tl; float *mw, *ml; int nw, nl, np; } dpo_pair;

static void dpo_pairs_free(dpo_pair *ps, int n) {
    for (int i = 0; i < n; i++) {
        free(ps[i].tw); free(ps[i].tl); free(ps[i].mw); free(ps[i].ml);
    }
    free(ps);
}

// The prompt (BOS unless no_bos, control tokens read as tokens) and the
// completion tokenized apart into one buffer, a slot spare for an end-of-turn
// token. Each part goes through tok_encode_fit: tok_encode truncates silently and
// no byte count bounds a token count. False on OOM or a text too large to count.
static bool pair_tokens(tokenizer *tok, const char *prompt, const char *completion,
                        bool no_bos, int32_t **out, int *np_out, int *nc_out) {
    int32_t *p = NULL, *c = NULL;
    int np = tok_encode_fit(tok, prompt, !no_bos, TOK_RAW, 0, &p);
    int nc = np >= 0 ? tok_encode_fit(tok, completion, false, TOK_TEXT, 0, &c) : -1;
    int32_t *t = nc >= 0 && np <= INT_MAX - nc - 1
               ? malloc(sizeof *t * ((size_t)np + (size_t)nc + 1)) : NULL;
    if (t) {
        if (np) memcpy(t, p, sizeof *t * (size_t)np);
        if (nc) memcpy(t + np, c, sizeof *t * (size_t)nc);
        *out = t;
        *np_out = np;
        *nc_out = nc;
    }
    free(p);
    free(c);
    return t != NULL;
}

static bool dpo_tokenize(tokenizer *tok, const char *prompt, const char *completion,
                         bool no_bos, int eot_id, bool eot,
                         int32_t **out, int *out_np, int *out_n) {
    int np = 0, nc = 0;
    if (!pair_tokens(tok, prompt, completion, no_bos, out, &np, &nc)) return false;
    if (eot) (*out)[np + nc++] = eot_id;
    *out_np = np;
    *out_n = np + nc;
    return true;
}

static bool dpo_pairs_load(tokenizer *tok, const char *path, bool no_bos,
                           int wctx, int eot_id, bool eot_all,
                           dpo_pair **out, int *out_n) {
    size_t data_n = 0;
    char *data = plat_read_file(path, MAX_INPUT_FILE, &data_n);
    if (!data) {
        fprintf(stderr, "error: cannot read %s\n", path);
        return false;
    }
    dpo_pair *ps = NULL;
    int n = 0;
    size_t off = 0;
    int line_no = 0;
    while (off < data_n) {
        const char *line = data + off;
        const char *nl = memchr(line, '\n', data_n - off);
        size_t line_n = nl ? (size_t)(nl - line) : data_n - off;
        off += line_n + (nl != NULL);
        line_no++;
        if (train_line_blank(line, line_n)) continue;
        jv *v = json_parse(line, line_n);
        const char *prompt = v && v->type == J_OBJ ? jv_str(jv_get(v, "prompt"), NULL) : NULL;
        const char *chosen = v && v->type == J_OBJ ? jv_str(jv_get(v, "chosen"), NULL) : NULL;
        const char *rejected = v && v->type == J_OBJ ? jv_str(jv_get(v, "rejected"), NULL) : NULL;
        if (!prompt || !chosen || !rejected) {
            fprintf(stderr, "error: %s line %d needs a JSON object with string "
                    "{\"prompt\",\"chosen\",\"rejected\"}\n", path, line_no);
            jv_free(v); goto fail;
        }
        jv *ev = jv_get(v, "end_of_turn");
        bool eot = eot_all;
        if (ev) {
            if (ev->type != J_BOOL) {
                fprintf(stderr, "error: %s line %d end_of_turn must be true or false\n",
                        path, line_no);
                jv_free(v); goto fail;
            }
            eot = ev->b;
        }
        if (eot && eot_id < 0) {
            fprintf(stderr, "error: %s line %d asks for an end-of-turn token but this "
                    "model declares none\n", path, line_no);
            jv_free(v); goto fail;
        }
        dpo_pair q = {0};
        int npw = 0, npl = 0;
        if (!dpo_tokenize(tok, prompt, chosen, no_bos, eot_id, eot, &q.tw, &npw, &q.nw) ||
            !dpo_tokenize(tok, prompt, rejected, no_bos, eot_id, eot, &q.tl, &npl, &q.nl)) {
            fprintf(stderr, "error: %s line %d could not be tokenized without "
                    "truncation\n", path, line_no);
            free(q.tw); free(q.tl); jv_free(v); goto fail;
        }
        jv_free(v);
        // A pair whose two halves tokenize the shared prompt differently is
        // not a pair over the same input, and the margin would then measure
        // the prompt as well as the completion. Refuse it by name.
        if (npw != npl || memcmp(q.tw, q.tl, sizeof(int32_t) * (size_t)npw) != 0) {
            fprintf(stderr, "error: %s line %d: the two completions do not share an "
                    "identical prompt encoding (%d vs %d tokens)\n", path, line_no, npw, npl);
            free(q.tw); free(q.tl); goto fail;
        }
        q.np = npw;
        if (q.nw < 2 || q.nl < 2) {
            fprintf(stderr, "error: %s line %d: a completion is empty\n", path, line_no);
            free(q.tw); free(q.tl); goto fail;
        }
        if (q.nw > wctx || q.nl > wctx) {
            fprintf(stderr, "error: %s line %d needs %d/%d tokens, past the %d-token "
                    "training context; raise --train-ctx or shorten it\n",
                    path, line_no, q.nw, q.nl, wctx);
            free(q.tw); free(q.tl); goto fail;
        }
        // transition t scores toks[t+1], so the completion's first target is
        // transition np-1
        q.mw = malloc(sizeof(float) * (size_t)(q.nw - 1));
        q.ml = malloc(sizeof(float) * (size_t)(q.nl - 1));
        if (!q.mw || !q.ml) {
            free(q.tw); free(q.tl); free(q.mw); free(q.ml); goto fail;
        }
        for (int i = 0; i < q.nw - 1; i++) q.mw[i] = i >= q.np - 1 ? 1.0f : 0.0f;
        for (int i = 0; i < q.nl - 1; i++) q.ml[i] = i >= q.np - 1 ? 1.0f : 0.0f;
        if (n == INT_MAX) { free(q.tw); free(q.tl); free(q.mw); free(q.ml); goto fail; }
        dpo_pair *grown = realloc(ps, sizeof(*ps) * ((size_t)n + 1));
        if (!grown) { free(q.tw); free(q.tl); free(q.mw); free(q.ml); goto fail; }
        ps = grown;
        ps[n++] = q;
    }
    free(data);
    if (!n) {
        fprintf(stderr, "error: %s has no pairs\n", path);
        dpo_pairs_free(ps, n);
        return false;
    }
    *out = ps; *out_n = n;
    return true;
fail:
    free(data);
    dpo_pairs_free(ps, n);
    return false;
}

// The text form of a JSONL example (pair_tokens). NULL on success, else why
// the line is refused.
static const char *train_text_tokens(tokenizer *tok, const char *prompt,
                                     const char *completion, bool no_bos,
                                     int32_t **out, int *np_out, int *nc_out) {
    return pair_tokens(tok, prompt, completion, no_bos, out, np_out, nc_out)
        ? NULL : "is too large to tokenize, or memory ran out tokenizing it";
}

// The id form: both arrays used exactly as given (no BOS added, nothing
// re-tokenized), each id a row of the model's vocabulary, into a buffer with
// the end-of-turn slot to spare. NULL on success, else why it is refused.
static const char *train_ids_tokens(jv *ptv, jv *ctv, int n_vocab,
                                    int32_t **out, int *np_out, int *nc_out) {
    int np = 0, nc = 0;
    int32_t *pt = json_token_ids(ptv, &np);
    int32_t *ct = pt ? json_token_ids(ctv, &nc) : NULL;
    if (!pt || !ct) {
        free(pt);
        return "needs \"prompt_tokens\" and \"completion_tokens\" as "
               "arrays of non-negative integer token ids";
    }
    const char *bad = np < 1 || nc < 1
        ? "needs at least one prompt token and one completion token" : NULL;
    for (int i = 0; i < np && !bad; i++)
        if (pt[i] >= n_vocab) bad = "has a prompt token id outside the vocabulary";
    for (int i = 0; i < nc && !bad; i++)
        if (ct[i] >= n_vocab) bad = "has a completion token id outside the vocabulary";
    int32_t *t = bad || np > INT_MAX - 1 - nc ? NULL
                 : malloc(sizeof *t * ((size_t)np + nc + 1));
    if (!bad && !t) bad = "ran out of memory loading its token ids";
    if (!bad) {
        memcpy(t, pt, sizeof *t * (size_t)np);
        memcpy(t + np, ct, sizeof *t * (size_t)nc);
        *out = t;
        *np_out = np;
        *nc_out = nc;
    }
    free(pt);
    free(ct);
    return bad;
}

// A text file read for its tokens is text (R6.68.24): a CR that immediately
// precedes an LF is dropped as the file is read, so a CRLF file and its LF twin
// give the same tokens on every platform and whichever editor saved them; a
// lone CR is content and stays. -f, --detect-watermark's text and runner
// train's DATA read through here (JSON and JSONL read the same: a CR between
// JSON tokens is whitespace). -p is not: its escapes are the user's own.
// plat_read_file's buffer, shortened in place and still NUL-terminated.
static char *text_file_read(const char *path, size_t *n_out) {
    size_t n = 0;
    char *b = plat_read_file(path, MAX_INPUT_FILE, &n);
    if (!b) return NULL;
    size_t w = 0;
    for (size_t r = 0; r < n; r++)
        if (!(b[r] == '\r' && r + 1 < n && b[r + 1] == '\n')) b[w++] = b[r];
    b[w] = 0;
    if (n_out) *n_out = w;
    return b;
}

// Resolve an image URI from a JSONL training file: data: URIs, file:// URIs,
// and absolute paths pass straight through; relative file paths are resolved
// strictly against the JSONL file's directory so a caller's launch directory
// can never shadow dataset-relative paths.
static char *train_resolve_mm_uri(const char *jsonl_path, const char *uri) {
    if (!uri || !*uri) return NULL;
    if (!strncmp(uri, "data:", 5) || !strncmp(uri, "file://", 7) ||
        !strncmp(uri, "http://", 7) || !strncmp(uri, "https://", 8) ||
        uri[0] == '/' || uri[0] == '\\' ||
        (isalpha((unsigned char)uri[0]) && uri[1] == ':'))
        return strdup(uri);
    const char *sl = strrchr(jsonl_path, '/');
    const char *bsl = strrchr(jsonl_path, '\\');
    if (bsl && (!sl || bsl > sl)) sl = bsl;
    if (!sl) return strdup(uri);
    size_t dlen = (size_t)(sl - jsonl_path);
    size_t ulen = strlen(uri);
    char *joined = malloc(dlen + 1 + ulen + 1);
    if (!joined) return NULL;
    memcpy(joined, jsonl_path, dlen);
    joined[dlen] = '/';
    memcpy(joined + dlen + 1, uri, ulen + 1);
    return joined;
}

static void train_dataset_images_sha256(const train_ex *exs, int n_ex, char out_hex[65]) {
    out_hex[0] = '\0';
    bool any = false;
    for (int i = 0; i < n_ex; i++) {
        if (exs[i].n_imgs > 0) { any = true; break; }
    }
    if (!any) return;
    char h[65];
    const char *seed = "xyntetik.runner.train.images.v1";
    envelope_data_sha256(seed, strlen(seed), h);
    char step_buf[256];
    for (int i = 0; i < n_ex; i++) {
        for (int k = 0; k < exs[i].n_imgs; k++) {
            int n = snprintf(step_buf, sizeof step_buf, "%s|%d|%d|%s",
                             h, i, k, exs[i].imgs[k].rgba_sha256);
            envelope_data_sha256(step_buf, (size_t)n, h);
        }
    }
    memcpy(out_hex, h, 65);
}

// Parse optional "image" / "images" on a JSONL training row, decode & preprocess
// into CHW float32 buffers, and expand the prompt's vision placeholder tokens
// into `mm` spans (with d_embeds allocated for Vision LoRA backward).
static bool train_row_attach_mm(runner_vision_model *vm, tokenizer *tok, int n_vocab,
                                const char *path, int line_no, const jv *v,
                                bool no_bos, bool ids_only,
                                int32_t **tokens_io, int *np_io, int nc,
                                train_mm_img **imgs_out, int *n_imgs_out,
                                runner_mm_turn **mm_out) {
    *imgs_out = NULL;
    *n_imgs_out = 0;
    *mm_out = NULL;
    jv *iv = jv_get((jv *)v, "image");
    jv *iav = jv_get((jv *)v, "images");
    if (!iv && !iav) return true;
    if (iv && iav) {
        fprintf(stderr, "error: %s line %d cannot specify both \"image\" and \"images\"\n",
                path, line_no);
        return false;
    }
    const char *uris[16];
    int n_imgs = 0;
    if (iv) {
        if (iv->type != J_STR || !iv->str[0]) {
            fprintf(stderr, "error: %s line %d \"image\" must be a non-empty string path or data URI\n",
                    path, line_no);
            return false;
        }
        uris[n_imgs++] = iv->str;
    } else {
        if (iav->type != J_ARR || iav->n > 16) {
            fprintf(stderr, "error: %s line %d \"images\" must be an array of up to 16 image strings\n",
                    path, line_no);
            return false;
        }
        for (int k = 0; k < iav->n; k++) {
            const jv *el = iav->items[k];
            if (!el || el->type != J_STR || !el->str[0]) {
                fprintf(stderr, "error: %s line %d \"images\"[%d] must be a non-empty string\n",
                        path, line_no, k);
                return false;
            }
            uris[n_imgs++] = el->str;
        }
        if (n_imgs == 0) return true;
    }
    if (ids_only) {
        fprintf(stderr, "error: %s line %d: --train-teacher does not support multimodal image rows\n",
                path, line_no);
        return false;
    }
    if (!vm) {
        fprintf(stderr, "error: %s line %d has image(s) but no --mmproj is loaded\n",
                path, line_no);
        return false;
    }

    int32_t marker_id = runner_vision_marker_id(vm, tok);
    if (marker_id < 0 || marker_id >= n_vocab) {
        fprintf(stderr, "error: %s line %d: model vocabulary lacks the vision placeholder token for %s\n",
                path, line_no, vm->proj_type);
        return false;
    }

    train_mm_img *imgs = calloc((size_t)n_imgs, sizeof *imgs);
    if (!imgs) {
        fprintf(stderr, "error: out of memory loading %s line %d images\n", path, line_no);
        return false;
    }
    runner_vision_embed stub[16];
    memset(stub, 0, sizeof stub);
    char verr[256] = "";
    for (int k = 0; k < n_imgs; k++) {
        char *resolved = train_resolve_mm_uri(path, uris[k]);
        runner_vision_image raw = {0};
        bool dok = resolved && runner_vision_decode_image_file(resolved, &raw, verr, sizeof verr);
        free(resolved);
        if (!dok || !runner_vision_preprocess(vm, &raw, &imgs[k].chw, &imgs[k].img_h,
                                              &imgs[k].img_w, verr, sizeof verr)) {
            runner_vision_image_free(&raw);
            train_mm_imgs_free(imgs, n_imgs);
            fprintf(stderr, "error: %s line %d image %d: %s\n", path, line_no, k + 1, verr);
            return false;
        }
        {
            char px_sha[65], hdr_buf[160];
            size_t px_bytes = (size_t)raw.width * (size_t)raw.height * 4u;
            envelope_data_sha256(raw.rgba, px_bytes, px_sha);
            int hn = snprintf(hdr_buf, sizeof hdr_buf, "rgba|%dx%d|%s", raw.width, raw.height, px_sha);
            envelope_data_sha256(hdr_buf, (size_t)hn, imgs[k].rgba_sha256);
        }
        int orig_w = raw.width, orig_h = raw.height;
        runner_vision_image_free(&raw);
        int ph = imgs[k].img_h / vm->patch_size;
        int pw = imgs[k].img_w / vm->patch_size;
        int mh = ph / vm->spatial_merge;
        int mw = pw / vm->spatial_merge;
        stub[k].data     = NULL;
        stub[k].patch_h  = ph;
        stub[k].patch_w  = pw;
        stub[k].merged_h = mh;
        stub[k].merged_w = mw;
        stub[k].n_tokens = mh * mw;
        stub[k].proj_dim = vm->proj_dim;
        stub[k].orig_w   = orig_w;
        stub[k].orig_h   = orig_h;
    }

    int32_t *orig = *tokens_io;
    int np = *np_io;
    int n_found = 0;
    for (int i = 0; i < np; i++)
        if (orig[i] == marker_id) n_found++;

    int32_t *pbuf = NULL;
    int np_in = np;
    const int32_t *pin = orig;
    if (n_found == 0) {
        int32_t q4_vs = -1, q4_ve = -1;
        if (vm->kind == RUNNER_VIS_QWEN3VL) {
            q4_vs = tok_find(tok, "<|vision_start|>");
            q4_ve = tok_find(tok, "<|vision_end|>");
            if (q4_vs < 0 || q4_vs >= n_vocab || q4_ve < 0 || q4_ve >= n_vocab)
                q4_vs = q4_ve = -1;
        }
        int per_img = (q4_vs >= 0) ? 3 : 1;
        int ins_at = (!no_bos && tok->add_bos && np >= 1 && orig[0] == tok->bos_id) ? 1 : 0;
        np_in = np + n_imgs * per_img;
        pbuf = malloc(sizeof(*pbuf) * (size_t)np_in);
        if (!pbuf) {
            train_mm_imgs_free(imgs, n_imgs);
            fprintf(stderr, "error: out of memory expanding %s line %d prompt\n", path, line_no);
            return false;
        }
        int w = 0;
        for (int i = 0; i < ins_at; i++) pbuf[w++] = orig[i];
        for (int k = 0; k < n_imgs; k++) {
            if (q4_vs >= 0) pbuf[w++] = q4_vs;
            pbuf[w++] = marker_id;
            if (q4_ve >= 0) pbuf[w++] = q4_ve;
        }
        for (int i = ins_at; i < np; i++) pbuf[w++] = orig[i];
        pin = pbuf;
    }

    int32_t *exp_p = NULL;
    int exp_np = 0;
    runner_mm_turn *mm = NULL;
    bool eok = runner_vision_expand_tokens(vm, tok, pin, np_in, stub, n_imgs,
                                           &exp_p, &exp_np, &mm, verr, sizeof verr);
    free(pbuf);
    if (!eok) {
        train_mm_imgs_free(imgs, n_imgs);
        fprintf(stderr, "error: %s line %d: %s\n", path, line_no, verr);
        return false;
    }
    for (int k = 0; k < mm->n_spans; k++) {
        size_t n_el = (size_t)mm->spans[k].n_tokens * (size_t)mm->spans[k].proj_dim;
        mm->spans[k].d_embeds = calloc(n_el ? n_el : 1u, sizeof(float));
        if (!mm->spans[k].d_embeds) {
            free(exp_p);
            runner_mm_turn_free(mm);
            train_mm_imgs_free(imgs, n_imgs);
            fprintf(stderr, "error: out of memory allocating vision gradient spans\n");
            return false;
        }
    }
    if (exp_np > INT_MAX - 1 - nc) {
        free(exp_p);
        runner_mm_turn_free(mm);
        train_mm_imgs_free(imgs, n_imgs);
        fprintf(stderr, "error: %s line %d expanded prompt is too large\n", path, line_no);
        return false;
    }
    int32_t *full = malloc(sizeof(*full) * ((size_t)exp_np + (size_t)nc + 1u));
    if (!full) {
        free(exp_p);
        runner_mm_turn_free(mm);
        train_mm_imgs_free(imgs, n_imgs);
        fprintf(stderr, "error: out of memory assembling %s line %d multimodal tokens\n",
                path, line_no);
        return false;
    }
    memcpy(full, exp_p, sizeof(*full) * (size_t)exp_np);
    if (nc > 0) memcpy(full + exp_np, orig + np, sizeof(*full) * (size_t)nc);
    free(exp_p);
    free(orig);
    *tokens_io = full;
    *np_io = exp_np;
    *imgs_out = imgs;
    *n_imgs_out = n_imgs;
    *mm_out = mm;
    return true;
}

// ids_only (--train-teacher): every line in the id form and no end-of-turn
// token appended, since the teacher's positions are the completion tokens as
// given and it has no row for a token added after them.
static bool train_examples_load(tokenizer *tok, int n_vocab, runner_vision_model *vm,
                                const char *path, bool no_bos, int wctx,
                                int eot_id, bool eot_all, bool ids_only,
                                train_ex **out, int *out_n) {
    size_t data_n = 0;
    char *data = text_file_read(path, &data_n);
    if (!data) {
        fprintf(stderr, "error: cannot read %s (regular files up to %u MiB "
                "are supported)\n", path, MAX_INPUT_FILE / (1024u * 1024u));
        return false;
    }
    train_ex *exs = NULL;
    int n_ex = 0;
    size_t path_n = strlen(path);
    bool jsonl = path_n >= 6 && strcmp(path + path_n - 6, ".jsonl") == 0;
    if (ids_only && !jsonl) {
        fprintf(stderr, "error: --train-teacher needs a .jsonl --train file "
                "in the id form (\"prompt_tokens\", \"completion_tokens\")\n");
        goto fail;
    }

    if (jsonl) {
        size_t off = 0;
        int line_no = 0;
        while (off < data_n) {
            const char *line = data + off;
            const char *nl = memchr(line, '\n', data_n - off);
            size_t line_n = nl ? (size_t)(nl - line) : data_n - off;
            off += line_n + (nl != NULL);
            line_no++;
            if (train_line_blank(line, line_n)) continue;

            jv *v = json_parse(line, line_n);
            bool obj = v && v->type == J_OBJ;
            // Two forms: text, tokenized here, or the token ids themselves.
            // The id form is how a rollout trains on exactly what it sampled:
            // decoding sampled ids and tokenizing the text again is not an
            // identity (a byte token that ends mid-character decodes to
            // U+FFFD, and a sampled split of a word need not be the split the
            // tokenizer picks), so a text round trip can train on tokens the
            // policy never produced.
            jv *ptv = obj ? jv_get(v, "prompt_tokens") : NULL;
            jv *ctv = obj ? jv_get(v, "completion_tokens") : NULL;
            bool ids = ptv || ctv;
            const char *prompt = obj ? jv_str(jv_get(v, "prompt"), NULL) : NULL;
            const char *completion = obj ? jv_str(jv_get(v, "completion"), NULL) : NULL;
            bool has_text = obj && (jv_get(v, "prompt") || jv_get(v, "completion"));
            if (ids ? (!ptv || !ctv || has_text) : (!prompt || !completion)) {
                fprintf(stderr, "error: %s line %d needs a JSON object with "
                        "string {\"prompt\",\"completion\"} or id arrays "
                        "{\"prompt_tokens\",\"completion_tokens\"}, one of "
                        "the two\n", path, line_no);
                jv_free(v);
                goto fail;
            }
            // "end_of_turn": true appends the template's turn terminator to
            // the completion as one more target; --train-eot does it for
            // every line. Opt-in, since a completion that is a file or a
            // code fragment must not learn to end a turn after it.
            jv *ev = jv_get(v, "end_of_turn");
            bool eot = eot_all;
            if (ev) {
                if (ev->type != J_BOOL) {
                    fprintf(stderr, "error: %s line %d end_of_turn must be true or false\n",
                            path, line_no);
                    jv_free(v);
                    goto fail;
                }
                eot = ev->b;
            }
            if (ids_only && (!ids || eot)) {
                fprintf(stderr, "error: %s line %d: --train-teacher scores the "
                        "completion as given, so it needs \"prompt_tokens\" and "
                        "\"completion_tokens\" ids and no end-of-turn token "
                        "appended (put it in completion_tokens)\n", path, line_no);
                jv_free(v);
                goto fail;
            }
            if (eot && eot_id < 0) {
                fprintf(stderr, "error: %s line %d asks for an end-of-turn token but "
                        "this model declares none\n", path, line_no);
                jv_free(v);
                goto fail;
            }
            jv *wv = jv_get(v, "weight");
            double weight = 1.0;
            if (wv) {
                if (wv->type != J_NUM || !fp_isfinite(wv->num) ||
                    wv->num < -(double)FLT_MAX || wv->num > (double)FLT_MAX) {
                    fprintf(stderr, "error: %s line %d weight must be a "
                            "finite number representable as f32\n", path,
                            line_no);
                    jv_free(v);
                    goto fail;
                }
                weight = wv->num;
            }

            int32_t *tokens = NULL;
            int np = -1, nc = -1;
            const char *bad = ids
                ? train_ids_tokens(ptv, ctv, n_vocab, &tokens, &np, &nc)
                : train_text_tokens(tok, prompt, completion, no_bos, &tokens,
                                    &np, &nc);
            if (bad) {
                fprintf(stderr, "error: %s line %d %s\n", path, line_no, bad);
                jv_free(v);
                goto fail;
            }
            train_mm_img *row_imgs = NULL;
            int row_n_imgs = 0;
            runner_mm_turn *row_mm = NULL;
            if (!train_row_attach_mm(vm, tok, n_vocab, path, line_no, v, no_bos, ids_only,
                                     &tokens, &np, nc, &row_imgs, &row_n_imgs, &row_mm)) {
                free(tokens);
                jv_free(v);
                goto fail;
            }
            if (eot && np >= 0 && nc >= 0) tokens[np + nc++] = eot_id;
            int total = np >= 0 && nc >= 0 ? np + nc : -1;
            if (np < 1 || nc < 1 || total > wctx) {
                if (total > wctx)
                    fprintf(stderr, "error: %s line %d is %d tokens, above "
                            "--train-ctx %d; refusing to truncate it\n", path,
                            line_no, total, wctx);
                else
                    fprintf(stderr, "error: %s line %d does not tokenize into "
                            "a prompt and completion\n", path, line_no);
                train_mm_imgs_free(row_imgs, row_n_imgs);
                runner_mm_turn_free(row_mm);
                free(tokens);
                jv_free(v);
                goto fail;
            }
            float *weights = malloc(sizeof(*weights) * (size_t)(total - 1));
            if (!weights) {
                fprintf(stderr, "error: out of memory loading %s line %d\n",
                        path, line_no);
                train_mm_imgs_free(row_imgs, row_n_imgs);
                runner_mm_turn_free(row_mm);
                free(tokens);
                jv_free(v);
                goto fail;
            }
            // Transition t predicts token t+1: completion targets begin at
            // transition np-1. Prompt transitions are fully masked.
            for (int i = 0; i < total - 1; i++)
                weights[i] = i >= np - 1 ? (float)weight : 0.0f;
            if (!train_example_append(&exs, &n_ex, tokens, weights, total, np,
                                      row_imgs, row_n_imgs, row_mm)) {
                fprintf(stderr, "error: out of memory loading training data\n");
                train_mm_imgs_free(row_imgs, row_n_imgs);
                runner_mm_turn_free(row_mm);
                free(tokens);
                free(weights);
                jv_free(v);
                goto fail;
            }
            jv_free(v);
        }
    } else {
        if (memchr(data, '\0', data_n)) {
            fprintf(stderr, "error: training text %s contains a NUL byte\n",
                    path);
            goto fail;
        }
        // sized to the encoding (tok_encode_fit), never cut at a buffer's end
        int32_t *all = NULL;
        int ntok = tok_encode_fit(tok, data, !no_bos, TOK_RAW, 0, &all);
        if (ntok < 0) {
            fprintf(stderr, "error: training text %s is too large, or memory ran "
                    "out tokenizing it\n", path);
            goto fail;
        }
        if (ntok < 2) {
            fprintf(stderr, "error: training text tokenizes to %d tokens\n",
                    ntok);
            free(all);
            goto fail;
        }
        for (int st = 0; st + 2 <= ntok; st += wctx - 1) {
            int n = ntok - st < wctx ? ntok - st : wctx;
            if (n < 2) break;
            int32_t *tokens = malloc(sizeof(*tokens) * (size_t)n);
            if (!tokens) {
                fprintf(stderr, "error: out of memory loading training data\n");
                free(all);
                goto fail;
            }
            memcpy(tokens, all + st, sizeof(*tokens) * (size_t)n);
            if (!train_example_append(&exs, &n_ex, tokens, NULL, n, 1, NULL, 0, NULL)) {
                fprintf(stderr, "error: out of memory loading training data\n");
                free(tokens);
                free(all);
                goto fail;
            }
        }
        free(all);
    }
    free(data);
    if (n_ex < 1) {
        fprintf(stderr, "error: no training examples in %s\n", path);
        train_examples_free(exs, n_ex);
        return false;
    }
    *out = exs;
    *out_n = n_ex;
    return true;

fail:
    free(data);
    train_examples_free(exs, n_ex);
    return false;
}

// One-shot and interactive CLI state has a shorter lifetime than the process
// in embedding/tests. Keep its teardown explicit instead of relying on exit(2)
// to reclaim it; that also makes the documented sanitizer command a real leak
// gate. Server mode owns and frees the same objects inside server_run().
static void cli_cleanup(engine *e, int32_t *toks, tokenizer *tok, model_t *m) {
    if (e) {
        schema_free((snode *)e->schema);
        if (e->dm) { model_free(e->dm); free(e->dm); }
        engine_release(e);
    }
    free(toks);
    tokenizer_free(tok);
    model_free(m);
    prefix_cache_clear();
}

// --tool-info resolves, from the model's chat template alone, which native
// tool-call protocol family the runtime speaks for this model and whether that
// protocol is native (vs the generic marker/envelope fallback): the same
// answer runner_telemetry.tool_protocol gives per request, from the
// template layer's own selection (tool_protocol_name), never a static
// arch->family table that would drift from the renderer.
static const char *tool_family_for(int tmpl, bool *native) {
    return tool_protocol_name(tmpl, native);
}

// One line of chat input, newline stripped, in a buffer that grows to fit it.
// NULL at EOF with nothing read, or on allocation failure (*oom set then).
//
// A fixed buffer here is not a truncation, it is a SPLIT: fgets stops at the
// buffer and the remainder of the same paste arrives as the next line, so
// pasting a file into chat asked two unrelated questions, the second starting
// mid-word. Callers free the result.
static char *read_line(FILE *f, bool *oom) {
#ifdef _WIN32
    // typed at a console: read in UTF-16, because the narrow read gives the
    // console's input code page rather than UTF-8 (compat.h)
    if (f == stdin && plat_is_terminal(0)) return plat_console_read_line(oom);
#endif
    // Byte by byte, not fgets: a NUL in piped input ended fgets' strlen
    // there, so the line was cut and its tail came back as the next line. A
    // line is text up to its first NUL wherever it goes next (the template,
    // the tokenizer call), so one that holds a NUL is refused and skipped.
    size_t cap = 1024, n = 0;
    char *buf = malloc(cap);
    if (!buf) { *oom = true; return NULL; }
    bool nul = false;
    for (;;) {
        int c = getc(f);
        if (c == EOF || c == '\n') {
            if (nul) {
                fprintf(stderr, "error: the input line holds a NUL byte; it was not sent\n");
                n = 0;
                nul = false;
                if (c == '\n') continue;
            }
            if (c == EOF && n == 0) { free(buf); return NULL; }
            buf[n] = 0;
            return buf;                      // EOF after a newline-less tail too
        }
        if (c == 0) nul = true;
        if (n + 1 >= cap) {
            // a gigabyte-long single chat line fails loudly
            if (cap > (size_t)INT_MAX / 2) { free(buf); *oom = true; return NULL; }
            char *bigger = realloc(buf, cap * 2);
            if (!bigger) { free(buf); *oom = true; return NULL; }
            buf = bigger;
            cap *= 2;
        }
        buf[n++] = (char)c;
    }
}

// A mode's own copy of the resolved prompt (cli_resolve_inputs unescaped
// the -p part once; unescaping again would rewrite the result)
static char *prompt_copy(const char *s) {
    size_t n = strlen(s) + 1;
    char *out = malloc(n);
    if (!out) { fprintf(stderr, "error: out of memory\n"); exit(1); }
    return memcpy(out, s, n);
}

static char *unescape(const char *s) {
    char *out = malloc(strlen(s) + 1);
    if (!out) { fprintf(stderr, "error: out of memory\n"); exit(1); }
    size_t m = 0;
    for (size_t i = 0; s[i]; i++) {
        if (s[i] == '\\' && s[i + 1]) {
            i++;
            switch (s[i]) {
                case 'n': out[m++] = '\n'; break;
                case 't': out[m++] = '\t'; break;
                case 'r': out[m++] = '\r'; break;
                case '\\': out[m++] = '\\'; break;
                default: out[m++] = '\\'; out[m++] = s[i]; break;
            }
        } else out[m++] = s[i];
    }
    out[m] = 0;
    return out;
}

// Requested help is an answer and goes to stdout; help printed BECAUSE
// something was wrong is a diagnostic and goes to stderr. `runner --help` is
// how a script or a package manifest discovers this interface, and a tool
// that answers that question on the error stream cannot be piped.
static void usage_to(FILE *f, const char *prog) {
    fprintf(f,
        "usage: %s -m model.gguf [options]\n"
        "       runner attest <verb> ...          records, keys, bundles, packs,\n"
        "                                         signatures (runner attest --help)\n"
        "       runner train DATA -m model.gguf   LoRA training (runner train --help)\n"
        "       runner derive -m P.gguf -o OUT.gguf RECIPE   make, measure and card a\n"
        "                                         file (runner derive --help)\n"
        "       runner recommend [--memory GIB]   the listed model files that fit\n"
        "                                         this machine (--info recommend)\n\n"
        "       runner cached [--json] [--sizes-only]  inventory the -hf cache offline\n\n"
        "One mode per run: a line that names two (-p beside --serve, --score\n"
        "beside --decide) is refused, never resolved by order.\n\n"
        "model and mode:\n"
        "  -m PATH        GGUF model file\n"
        "  -hf REPO[:TAG] fetch the GGUF from the Hugging Face Hub instead\n"
        "                 (owner/repo, TAG picks the quant when the repo has\n"
        "                 several; cached under ~/.cache/xyntetik-runner/hf,\n"
        "                 sha256-verified; HF_TOKEN for gated repos)\n"
        "  --pull REPO[:TAG] download and verify what -hf would fetch, print\n"
        "                 its path and size (with --json, one JSON object) and\n"
        "                 exit; nothing is loaded\n"
        "  -p TEXT        prompt (one-shot completion; \\n etc. are unescaped)\n"
        "  -f FILE        read prompt from file, as written, CRLF read as LF\n"
        "                 (appended after -p text)\n"
        "  -i             interactive chat mode\n"
        "  --serve        HTTP server mode (OpenAI-compatible API)\n"
        "  --port N       server port (default 8080; --serve only)\n"
        "  --parallel N   parallel inference slots in server mode (default 1)\n"
        "                 -m \"name=path,name2=path2\" serves multiple models,\n"
        "                 loading the requested one on demand (swap mode)\n"
        "  --ttl N        swap mode: unload an idle model after N seconds\n"
        "                 (default 300, 0 = never; --serve only)\n"
        "  --force-uncertified  load a model whose measured-envelope sidecar\n"
        "                 records an OUTSIDE-envelope verdict for this runtime\n"
        "                 (refused by default): loads with a loud warning\n"
        "  --json [FILE]  constrain output to a single valid JSON object, or\n"
        "                 to the JSON Schema in FILE (with --pull or runner\n"
        "                 cached: print the result as one JSON object)\n"
        "  --info KIND    answer a question and exit. caps: machine\n"
        "                 capabilities as JSON (needs no -m). tools: load -m\n"
        "                 and print its native tool-call protocol, chat\n"
        "                 template and sampling preset. adapter: whether an\n"
        "                 adapter can be served on -m and trained on it, with\n"
        "                 the reason when it cannot. doctor: load -m, run one\n"
        "                 short probe and print a diagnostic report (version,\n"
        "                 placement, template, sampler, memory, timings,\n"
        "                 findings and a next step each; no prompt or reply\n"
        "                 text unless --doctor-include-text is given). fit:\n"
        "                 whether -m fits this machine (RAM, and on a discrete\n"
        "                 GPU the layers the offload budget holds); reads only\n"
        "                 the header, so a partial download works. recommend\n"
        "                 (also runner recommend): the listed model files that\n"
        "                 fit this machine, largest first, each with its\n"
        "                 measured fidelity line or named unmeasured; offline\n"
        "                 cached (also runner cached): files in the -hf cache,\n"
        "                 with sizes and full SHA-256 digests; offline\n"
        "  --format F     with --info fit or --fit: text (default) or json, one\n"
        "                 object on stdout (schema xyntetik.runner.fit.v1)\n"
        "  --sizes-only   with runner cached: skip content hashing (fast)\n"
        "  --memory GIB   with --info recommend: plan for this much RAM\n"
        "                 instead of this machine's\n"
        "  --ram-share F  with --info recommend: the share of the RAM the\n"
        "                 resident weights may take, 0.1 to 1 (default 0.5)\n"
        "  --roster FILE  with --info recommend: read this docs/model-tiers.json\n"
        "                 instead of the copy built into this runner\n"
        "  --doctor-include-text  with --info doctor: keep the probe's text\n"
        "  --bench-json   run a small decode benchmark and print JSON metrics\n"
        "  --score [N]    teacher-forced scoring: per-token log P(token|prefix)\n"
        "                 over the raw -p/-f text (no template, no sampling),\n"
        "                 printed as JSON with NLL and perplexity; N (1-256)\n"
        "                 also prints each position's N most likely tokens\n"
        "  --score-out F  with --score: write the JSON to F, not stdout\n"
        "  --score-tokens N  with --score: score the text's first N tokens only\n"
        "  --score-ids F  with --score: score the token ids in F (a JSON array of\n"
        "                 integers) in place of a -p/-f text: no tokenizer runs and\n"
        "                 no BOS is added, so the positions are the file's own\n"
        "  --score-ref F  with --score: stream pre-computed reference logits from\n"
        "                 pinned manifest F (xyntetik.runner.ref-logits.v1) for\n"
        "                 exact full-vocabulary float64 KL\n"
        "  --decide FILE  typed decisions: one /v1/decide request per line of\n"
        "                 FILE (state, questions[{question, options}]), one\n"
        "                 response per line on stdout; options scored verbatim\n"
        "                 in context, no sampling (- reads stdin)\n"
        "  --systemone FILE  Clef typed decisions: one /v1/systemone request\n"
        "                 (model, state, questions) per line of FILE, one\n"
        "                 response per line on stdout (- reads stdin)\n"
        "  --version      print the runner version and exit\n"
        "  -v             verbose model info\n"
        "  -h, --help     print this help to stdout and exit\n\n"
        "rewriting the file (one pass, one output):\n"
        "  --rewrite OUT  write a rewritten model to OUT.gguf and exit, with a\n"
        "                 provenance record beside it. Without a trigger below\n"
        "                 this is a requantization (see --quant)\n"
        "  --quant T      quantize target:\n"
        "                 " QUANT_TYPE_NAMES "\n"
        "                 (default q4_0, or keep when --prune-experts,\n"
        "                 --remove-sublayer or --merge-lora is the reason to\n"
        "                 rewrite)\n"
        "  --type-plan PLAN.json  per-tensor precision while rewriting:\n"
        "                 {\"default\":\"keep\",\"rules\":[{\"match\":\"_exps.weight\",\n"
        "                 \"type\":\"q4_0\"}]}. First matching rule wins; types are:\n"
        "                 " QUANT_TYPE_NAMES ".\n"
        "                 Per-tensor is the finest GGUF can express: experts are stored\n"
        "                 stacked, one tensor per layer, so per-EXPERT\n"
        "                 precision is not representable\n"
        "                 A rule's \"match\" is a SUBSTRING of the tensor's name\n"
        "                 (\"output.weight\" also takes every attn_output.weight);\n"
        "                 {\"name\":\"output.weight\",\"type\":\"q6_k\"} takes that one\n"
        "                 tensor only. The first rule that applies wins.\n"
        "  --type-plan-strict  with --type-plan: fail before writing when\n"
        "                 any rule would be declined or fall back, or a rule\n"
        "                 does not take the tensors it names, instead of\n"
        "                 reporting it and writing the file\n"
        "  --type-plan-show  with -m and --type-plan: write nothing; print per\n"
        "                 tensor (JSON lines) the rule that applied, the type\n"
        "                 asked and the type the rewrite would write, then each\n"
        "                 rule's count and warning\n"
        "  --imatrix FILE  importance matrix (llama.cpp's GGUF or legacy .dat\n"
        "                 imatrix) weighting %s\n"
        "                 toward input columns a calibration text drives hardest;\n"
        "                 other types are written as without it. Named by sha256\n"
        "                 in the provenance record\n"
        "  --quant-error OUT.jsonl  write no model: per tensor a rewrite would\n"
        "                 quantize, the bytes and weighted squared round-trip\n"
        "                 error of each --quant type (a comma list, e.g.\n"
        "                 q4_0,q3_k), with --imatrix's weights when given;\n"
        "                 scripts/type-plan-by-sensitivity.py writes a\n"
        "                 --type-plan from it\n"
        "  --prune-experts LIST.json  drop MoE experts per layer while\n"
        "                 rewriting: {\"layer_N\":[kept expert ids...]};\n"
        "                 a layer absent from the file keeps every expert.\n"
        "                 Combine with --quant to also requantize survivors\n"
        "  --remove-sublayer attn:N[,mlp:M,...]  drop block N's attention\n"
        "                 (or block M's dense FFN) tensors while rewriting;\n"
        "                 the absence is declared by a 0 in the per-block\n"
        "                 attention.head_count / head_count_kv (or\n"
        "                 feed_forward_length) array, the convention other\n"
        "                 GGUF tooling reads; the block's pre-norm stays. The runner\n"
        "                 omits the branch and reserves no KV rows for it\n"
        "                 (CPU path). A mechanism, not a quality claim:\n"
        "                 measure the artifact against its parent\n"
        "  --merge-lora   trigger: fold --lora into the base weights instead,\n"
        "                 W' = W + (alpha/r)*B*A per adapted projection, each\n"
        "                 tensor requantized to its own type (or --quant T),\n"
        "                 with an OUT.gguf.merge.json record. The merged file\n"
        "                 runs in any GGUF runtime, but a quantized output type\n"
        "                 rounds the delta through its grid: measure the merged\n"
        "                 artifact before trusting it; base + --lora stays the\n"
        "                 exact form. Refused (destination untouched) when the\n"
        "                 output keeps under 50%% of the delta; the kept share\n"
        "                 and changed bytes go in the record\n"
        "  --merge-allow-erased  with --merge-lora: write the merge even\n"
        "                 when the output grid rounded the delta away\n"
        "  --context-surgery  trigger: compile -c and --rope yarn=F into the\n"
        "                 GGUF metadata instead; tensor payloads are\n"
        "                 independently verified unchanged\n\n"
        "records and verification (runner attest --help for the rest):\n"
        "  --record PATH  with -p: record the run as a replay-verifiable\n"
        "                 transcript at PATH (xyntetik.runner.transcript.v2:\n"
        "                 model base name and sha256, binary sha256, profile\n"
        "                 and route, config, seed,\n"
        "                 prompt and output token ids, chain hash; same binary\n"
        "                 + same record replays bit-exact, cross-ISA replays\n"
        "                 token-exact). With --serve: PATH is a directory that\n"
        "                 receives one such receipt per finished generation,\n"
        "                 chained in write order across restarts; each\n"
        "                 response's runner_telemetry.receipt names its file\n"
        "  --record-keep N  with --serve: keep the newest N receipts (default\n"
        "                 0: all)\n"
        "  --record-prev F  with --record: link the new record to F (its chain\n"
        "                 hash becomes this record's chain.prev); with\n"
        "                 --verify: check that link (UNVERIFIABLE on a break)\n"
        "  --sign-key F   with --record: sign the receipt with the key in F;\n"
        "                 with --rewrite or runner train: sign the step's\n"
        "                 provenance record (a signature over every byte\n"
        "                 before the ,\"signature\" key, chain hash included;\n"
        "                 the object names the algo)\n"
        "  --verify F     replay a transcript (see --record) against the\n"
        "                 loaded -m model (without -m: the file the record's\n"
        "                 model.name names, in the working directory) and\n"
        "                 byte-diff the result; the route it ran must match on\n"
        "                 the same backend. Verdicts:\n"
        "                 VERIFIED (exit 0; tier T1 same-binary or T2\n"
        "                 token-replay), DIVERGED at token N (exit 2),\n"
        "                 UNVERIFIABLE (exit 3: bad chain hash, wrong model\n"
        "                 sha, wrong adapter, or output shaped by a constraint\n"
        "                 the replay would not reproduce; --json and\n"
        "                 --ignore-eos must match the record's). The record's\n"
        "                 config and seed override CLI sampling flags\n"
        "  --require-signed  with --verify: an unsigned record is UNVERIFIABLE\n"
        "  --trust-key K  the public key a record, bundle, pack, lineage or\n"
        "                 snapshot manifest must be signed by: its hex, sha256:\n"
        "                 plus the hex SHA-256 of its bytes, or a file holding\n"
        "                 either (runner attest keygen's output as written)\n"
        "  --require-eval K  refuse to load -m unless it carries a passing\n"
        "                 evaluation of kind K (fidelity) made for\n"
        "                 this file, signed by --trust-key when given\n"
        "                 (scripts/eval-record.py writes them)\n"
        "  --model-sig F  OpenSSF Model Signing bundle for -m (default: -m's\n"
        "                 path + .sig when it exists); verified against\n"
        "                 --model-pubkey at load, key method only (P-256/384/521)\n"
        "  --model-pubkey F  PEM public key the model signature must verify\n"
        "                 with; an explicit --model-sig that does not verify\n"
        "                 refuses the load\n"
        "  --require-signed-model  refuse to load -m unless its OMS signature\n"
        "                 verifies with --model-pubkey\n"
        "  --mmproj F     multimodal vision projector GGUF (Inkling 2, Qwen4,\n"
        "                 NemoChonk / Pixtral, Muse-Glimmer-1.5, Kimi-K3.1-Pro;\n"
        "                 auto-detected when a unique *mmproj*.gguf sits beside\n"
        "                 the model)\n"
        "  --no-mmproj    disable automatic *mmproj*.gguf companion discovery\n"
        "  --vision-lora M  vision LoRA scope for runner train with --mmproj:\n"
        "                 all (default: ViT + projector), projector, or off\n"
        "  --image F      attach image file F (PNG, JPEG, PPM/PGM, BMP, or\n"
        "                 data:image/...;base64,...; repeatable up to 16) to\n"
        "                 a one-shot prompt or interactive chat (-i)\n"
        "  --lora-sig F   OMS bundle for the --lora adapter (default: its path\n"
        "                 + .sig when it exists); verified with --model-pubkey,\n"
        "                 and required by --require-signed-model like the model\n"
        "  --watermark F  mark sampled output with the tournament watermark\n"
        "                 key F (-p runs and --serve; off by default; greedy is\n"
        "                 never changed); records carry its key id, and\n"
        "                 --verify replays a marked record only with F\n"
        "  --sessions DIR  with --serve: POST /v1/runner/sessions starts a\n"
        "                 raw-prompt generation that suspend_after N images\n"
        "                 into DIR; POST /v1/runner/sessions/{id}/resume\n"
        "                 continues it exactly (fork_seed S forks it); GET and\n"
        "                 DELETE /v1/runner/sessions/{id}\n"
        "  --kv-snapshots DIR  with --serve: POST /v1/runner/contexts/{id}/\n"
        "                 snapshot writes a named context to DIR (KV + manifest\n"
        "                 with its digests, model, KV type and producing receipt,\n"
        "                 signed with --sign-key); {\"id\",\"snapshot\"} on\n"
        "                 POST /v1/runner/contexts loads one back, refusing\n"
        "                 another model, KV type or changed bytes, and, with\n"
        "                 --trust-key or --sign-key, any manifest not signed\n"
        "                 by that key\n"
        "  --kv-snapshots-auto TOKENS[:MB]  with --kv-snapshots: write a snapshot\n"
        "                 of a chat request's preamble (its system message and\n"
        "                 tools) of TOKENS or more after prefilling it cold, and\n"
        "                 load it when a later process meets the same preamble;\n"
        "                 keeps up to MB megabytes of them (8192)\n"
        "  --session-out F  with -p or --resume: write the generation's image\n"
        "                 to F (tokens, KV and recurrent state, sampler and rng,\n"
        "                 constraint, next-token logits; SHA-256 trailer; never\n"
        "                 overwritten). CPU, solo step loop, finite -n\n"
        "  --suspend-after N  stop after N generated tokens and write the\n"
        "                 image there (with --session-out)\n"
        "  --resume F     continue the generation imaged in F with the same -m:\n"
        "                 the continuation, and its image, are the ones the\n"
        "                 uninterrupted run makes, byte for byte\n"
        "  --fork-seed N  with --resume: continue under rng seed N instead of\n"
        "                 the image's own (a reproducible fork)\n\n"
        "generation:\n"
        "  -n N           max tokens to generate (default 256, -1 = until EOS)\n"
        "  -c N, --context N, --ctx N  context length, with optional k/m suffix\n"
        "                 such as 64k or 1m (default: min(model max, 4096),\n"
        "                 or 262144 on nemochonk; under --reserve the default\n"
        "                 is the auto-fit instead, the context the reservation\n"
        "                 leaves after the weights)\n"
        "  -b N           prompt batch size, with optional k/m suffix (default\n"
        "                 by total RAM: 64 below 6 GB, 256 below 12 GB, else 512;\n"
        "                 --gpu off caps it at 256)\n"
        "  -t N           threads (default: physical cores, capped at 32)\n"
        "  -s N           RNG seed (default: time)\n"
        "  --think [on|off|auto]  in -i chat, request the family's thinking\n"
        "                 prompt shape (on; bare --think is on), its\n"
        "                 non-thinking shape (off), or what the family's own\n"
        "                 reference template renders (auto, the default).\n"
        "                 Server requests use enable_thinking\n"
        "  --temp F       temperature (0 = greedy: returns the model's argmax\n"
        "                 with no repeat penalty applied)\n"
        "  --top-k N      top-k (0 = off)\n"
        "  --top-p F      top-p\n"
        "  --min-p F      min-p vs the top candidate (0 = off)\n"
        "  --repeat-penalty F  penalty on recently emitted tokens (1 = off)\n"
        "                 the five options above default to the model family's\n"
        "                 published settings; see --info caps for the presets\n"
        "  --rope SPEC    position scaling, a comma list of linear=F (force\n"
        "                 linear rope scaling by F), yarn=F (override a model's\n"
        "                 native YaRN factor, keeping its original context and\n"
        "                 correction parameters) and base=F (override the rope\n"
        "                 frequency base); linear and yarn exclude each other.\n"
        "                 Beyond the training context, YaRN is applied\n"
        "                 automatically without any of this\n"
        "  --system TEXT  system prompt for interactive chat (-i) only\n"
        "  --chat-template chatml|chatml-think|llama2|llama3|mistral|mistral-v1|\n"
        "                 mistral-nemo|mistral-sys|mistral-v15|zephyr|phi3|phi4|gemma|gemma4|gemma4-mainline|\n"
        "                 apertus|apertus15|ornith|qwen35|qwen35-nothink|qwen36|nemotron|\n"
        "                 nemotron35|hermes4|granite|granite4|granite42|\n"
        "                 qwen38|qwen3-coder|mellum|minicpmv|minicpmv-fixed|\n"
        "                 muse|muse15|harmony|raw\n"
        "                 (default: auto). Applies to chat and --serve; not\n"
        "                 valid with a multi-model -m swap set\n"
        "  --no-bos       do not add BOS token\n"
        "  --ignore-eos   keep generating past end-of-text tokens\n"
        "  --reasoning-effort low|high|max  default Mistral v15 / NemoChonk\n"
        "                 reasoning effort header (default: high, overriding\n"
        "                 third-party templates that default to low). Per\n"
        "                 request: reasoning_effort\n"
        "  --reasoning-budget N  close a reasoning turn once it has spent N\n"
        "                 tokens (budget forcing; 0 = off, the default). Per\n"
        "                 request: reasoning_max_tokens. Needs a model whose\n"
        "                 reasoning turn ends on a single token\n"
        "  --reasoning-budget-message S  the sentence the forced close writes\n"
        "                 before the close token (default: a short neutral\n"
        "                 one; \"\" for a bare close). Per request:\n"
        "                 reasoning_budget_message\n"
        "  --reasoning-temp F  temperature for REASONING turns only; calls and\n"
        "                 answers keep the request's own sampler (off by\n"
        "                 default). Per request: reasoning_temperature, with\n"
        "                 reasoning_top_p / reasoning_min_p / reasoning_top_k\n"
        "  --loop-guard   close a reasoning turn that starts repeating (a span\n"
        "                 repeated back to back); off by default. Per request:\n"
        "                 loop_guard, loop_guard_span/repeats/window,\n"
        "                 loop_guard_everywhere\n"
        "  --bare-recipients  Muse only: write a bare tool name verbatim in\n"
        "                 the system turn's valid-recipients line (\"read\")\n"
        "                 instead of the reference's namespace pattern\n"
        "                 (\"read.*\"); off by default (the reference\n"
        "                 rendering). Per request: bare_recipients\n\n"
        "placement and memory:\n"
        "  --gpu auto|off|N  GPU offload if a backend is available (auto, the\n"
        "                 default), none (off), or exactly N leading layers on\n"
        "                 the GPU with the rest on the CPU (0 = off)\n"
        "  --gpu-route R  CUDA arithmetic routes: reference, or a comma list of\n"
        "                 tc2, sm80, attn-tile, attn-dec, attn-tc, moe-tc,\n"
        "                 moe-grouped, moe-limb (recorded in transcripts and\n"
        "                 receipts; --verify uses the record's)\n"
        "  --cpu-moe [N|auto]  keep sparse MoE expert FFNs in RAM while CUDA\n"
        "                 runs attention and other dense tensors on the GPU.\n"
        "                 Bare = every expert layer on the host; N = only the\n"
        "                 deepest N expert layers (the rest stay on the GPU);\n"
        "                 auto = fill the VRAM budget with expert banks first\n"
        "  --wait-for-vram [S]  when another registered runner is holding the\n"
        "                 GPU, queue for up to S seconds instead of refusing\n"
        "                 (bare: 300). --serve queues by default; 0 refuses at\n"
        "                 once, naming who holds what, which is the default\n"
        "                 for every other mode\n"
        "  --vram-priority N  advisory small-integer priority (default 0,\n"
        "                 also RUNNER_VRAM_PRIORITY). Shown in the refusal\n"
        "                 listing; among several --wait-for-vram waiters on\n"
        "                 one GPU, a higher N is admitted first once space\n"
        "                 frees, but only among waiters that currently fit.\n"
        "                 No effect without --wait-for-vram.\n"
        "  --yield-on-request [on|off]  in --serve, release the resident model\n"
        "                 at the next idle point between requests when another\n"
        "                 process has asked it to (vram_request_yield). A\n"
        "                 request, never preemption: nothing forces this. On\n"
        "                 by default when serving; off keeps the model\n"
        "  --reserve P | vram=P,ram=P,cpu=P  cap this runner at P%% of TOTAL\n"
        "                 VRAM and RAM (one number), or each budget by name:\n"
        "                 vram, ram, or cpu (size the thread count as P%% of\n"
        "                 cores). Without -c the context is auto-fit to\n"
        "                 whatever the reservation leaves after the weights\n"
        "  --kv f16|f32|q8|k8v4|fp4  KV cache storage (default f16). q8 roughly\n"
        "                 halves the cache; k8v4 keeps K at q8 and stores V as\n"
        "                 fp4 (about 41%% of f16); fp4 stores both as fp4 (about\n"
        "                 28%%; E2M1 values, one UE4M3 scale per 16 channels,\n"
        "                 quantised after RoPE). All three are lossy: output\n"
        "                 differs from an f16 cache, fp4 K costs the most.\n"
        "                 f32 keeps K and V unrounded (twice the f16 cache; on\n"
        "                 the CPU and CUDA, not Metal): a measurement instrument,\n"
        "                 not a speed or quality default\n"
        "  --kv-ring auto|on|off  give sliding-window layers only their window\n"
        "                 of KV rows (output-identical to the flat cache). auto\n"
        "                 (default): on when the weights and the flat cache do\n"
        "                 not fit the device budget or RAM; -v says why. A\n"
        "                 shared-prefix hit is lost when the cached prompt runs\n"
        "                 past the shared part by more than one batch.\n"
        "                 RUNNER_KV_RING overrides it\n"
        "  --mlock        wire the weights into RAM so the OS cannot evict them.\n"
        "                 Off by default and allowed to fail: on a machine with\n"
        "                 little headroom, locking the model can cause the very\n"
        "                 pressure it avoids. Without it a loaded machine can\n"
        "                 page the weights out and every token reads from disk.\n"
        "                 A Gemma 4 E-series per-layer token table, read one row\n"
        "                 per token, is left out and stays pageable\n"
        "  --moe-prefetch on|off|auto   hand routed experts to the OS as whole\n"
        "                 blocks before the FFN reads them (MoE models only).\n"
        "                 auto (default): on for Apple Silicon when the weights\n"
        "                 exceed available RAM, measured 1.26-1.43x decode\n"
        "                 there, and off elsewhere, where the same A/B\n"
        "                 measured nothing on fast storage\n"
        "  --hot-experts N  nemochonk hybrid placement: number of hot routed\n"
        "                 experts per trunk MoE sublayer held in device memory\n"
        "                 (default: file's nemochonk.expert_hot_count, 60/512)\n"
        "  --pcie-frac F  nemochonk dual-bus streaming: fraction [0.0..1.0] of\n"
        "                 missed DDR5 warm-expert groups per MoE sublayer\n"
        "                 streamed to the device (CUDA or Metal)\n"
        "                 concurrently with CPU AVX2/AVX-512 workers (0 = off)\n"
        "  --mtp-vocab N  nemochonk MTP drafter: optional vocabulary prefix\n"
        "                 size evaluated by the draft LM head (0 = full vocab;\n"
        "                 e.g. 32768 trims draft LM-head bandwidth 8x)\n"
        "  --no-mtp       nemochonk: never bind the Depth-3 MTP drafter block\n"
        "                 (fit charges it only where --draft mtp binds it)\n"
        "  --draft SOURCE  speculative decoding from one source per run: PATH\n"
        "                 (a small same-vocab GGUF; one-shot, chat and\n"
        "                 single-model --serve), mtp (the model's own\n"
        "                 NextN/MTP head, on the CPU, or on CUDA or Metal\n"
        "                 with the whole trunk on the device), mtp:FILE (that\n"
        "                 head from a companion GGUF, an MTP-only export, when the\n"
        "                 model file carries none) or lookup (n-gram matches in\n"
        "                 the context itself: no weights, no draft forward),\n"
        "                 or off (none, not even a default: on CUDA with every\n"
        "                 layer on the device a server request with\n"
        "                 draft_hints takes lookup)\n"
        "  --draft-k N    draft tokens per round (3 for nemochonk MTP,\n"
        "                 otherwise 4, or on full CUDA 7 for lookup and 2\n"
        "                 for the NextN head)\n"
        "  --draft-conf-min P  halt chained speculative drafting when draft\n"
        "                 token softmax probability falls below P [0.0..1.0]\n"
        "                 (default 0 = off; first draft token is always kept)\n"
        "  --draft-required  fail instead of decoding plain if --draft PATH is\n"
        "                 refused (local CLI only; serve mode reports\n"
        "                 draft.active from /v1/capabilities)\n\n"
        "adapters:\n"
        "  --lora FILE    load a LoRA adapter GGUF beside the frozen base\n"
        "                 (dense projections, on the CPU and on an offloaded\n"
        "                 CUDA or Metal block; fails closed otherwise)\n"
        "  --lora-scale F multiply the adapter's trained alpha/r (default 1.0)\n"
        "  --adapter NAME=PATH  with --serve: load a LoRA adapter once and serve\n"
        "                 it per request as \"model\": \"<model>:NAME\" (on CPU,\n"
        "                 CUDA and Metal; repeatable, up to 16; exclusive\n"
        "                 with --lora; --lora-scale applies)\n\n"
        "process:\n"
        "  --parent-pid N exit when process N dies, not when the thread that\n"
        "                 launched this one does (supervisor cleanup)\n\n"
        "older spellings, still accepted and meaning the same: --json-schema F\n"
        "(--json F); --no-think (--think off); --gpu-layers N\n"
        "(--gpu N); --reserve-vram P, --reserve-ram P, --reserve-cpu P (--reserve\n"
        "vram=P,...); --rope-scale F, --yarn-factor F, --rope-base F (--rope\n"
        "linear=F, yarn=F, base=F); --mtp, --mtp-file F, --draft-lookup (--draft mtp,\n"
        "mtp:F, lookup); --score-top N (--score N); --transcript F and --receipts DIR\n"
        "(--record PATH); --receipts-keep N (--record-keep N); --transcript-prev F\n"
        "(--record-prev F); --quantize OUT, --merge-lora OUT, --context-surgery OUT\n"
        "(--rewrite OUT with the trigger); --caps, --tool-info, --adapt-info,\n"
        "--doctor, --fit PATH (--info caps|tools|adapter|doctor|fit); the --train\n"
        "family (runner train); --keygen, --sign-record, --check-record, --lineage,\n"
        "--export-bundle, --check-bundle, --export-pack, --check-pack, --sign-model,\n"
        "--watermark-keygen, --detect-watermark (runner attest).\n",
        prog, quantize_imatrix_type_names());
}

// The verbs' part of `runner attest --help`, also cut per verb for `runner
// attest VERB --help` (usage_attest_verb_to): a verb's block is its synopsis
// line at two spaces and every deeper-indented line after it.
static const char ATTEST_VERBS[] =
    "  keygen OUT [--algo ed25519|ml-dsa-44]\n"
    "        write a receipt-signing key (xyntetik.runner.signkey.v1) to\n"
    "        OUT and print its public key. ed25519 is the default (32-byte\n"
    "        key, 64-byte signature); ml-dsa-44 is FIPS 204 post-quantum\n"
    "        (1312-byte key, 2420-byte signature, deterministic). OUT must\n"
    "        not exist: a key is never replaced\n"
    "  sign RECORD --key KEYFILE [--prev PREV]\n"
    "        sign any JSON object file in place: the transcript's chain and\n"
    "        signature objects; --prev links it to record PREV\n"
    "  check RECORD [--trust-key K]\n"
    "        verify one record's signature and chain fields\n"
    "  lineage FILE [--trust-key K]\n"
    "        walk FILE's provenance chain (a model or adapter file, its\n"
    "        record, an answer's receipt, or a receipts directory) back to\n"
    "        its origins: every link re-hashed, every signature checked,\n"
    "        an unlearned adapter's parent record too; a cycle or a chain\n"
    "        longer than 32 links is broken.\n"
    "        Exit 0 verified and signed, 1 consistent but not all signed,\n"
    "        2 broken or no record\n"
    "  replay RECORD [-m BASE] [--data FILE] [--teacher DIR] [--lora FILE] [--trust-key K]\n"
    "         [--allow-same-binary]\n"
    "        replay a training record (.train.json) on CPU and check the\n"
    "        output sha256 byte for byte. Pre-flight checks schema,\n"
    "        signature (--trust-key), runner version, build compatibility\n"
    "        (T3=1, or same binary with --allow-same-binary) and every\n"
    "        input hash before training starts. Exit 0 VERIFIED, 2 MISMATCH\n"
    "        or refused, 1 error\n"
    "  unlearn RECORD --parent-data DATA1 --dropped D [-m BASE] [--allow-same-binary]\n"
    "        audit an unlearned adapter (runner train --unlearn): DATA1 is the\n"
    "        parent record's data, D the dropped rows' file, DATA1 less every\n"
    "        line of D the retained data, then replay as above. Exit 0\n"
    "        VERIFIED, 2 MISMATCH or refused, 1 error\n"
    "  bundle RECEIPT OUT_DIR [--model-sig F] [--model-pubkey F] [--key KEYFILE]\n"
    "        put the receipt, its model signature and key, the receipt\n"
    "        key's fingerprint and a sha256 manifest in one directory a\n"
    "        verifier can take; --key signs the manifest\n"
    "  check-bundle DIR [--trust-key K]\n"
    "        verify a bundle offline: files match the manifest, the chain\n"
    "        recomputes, signatures verify. Exit 0 OK, 2 BAD, 3\n"
    "        UNVERIFIABLE. Does not replay: that is --verify with the model\n"
    "  pack RECEIPTS_DIR OUT_DIR [--envelope F] [--attach F]... [--model-sig F]\n"
    "       [--model-pubkey F] [--key KEYFILE]\n"
    "        an evidence pack of every receipt-*.json in RECEIPTS_DIR (one\n"
    "        model, one build), the model signature and key, the envelope\n"
    "        manifest the receipts name and attached files (oversight\n"
    "        records, ...), under a sha256 manifest with one inference per\n"
    "        receipt and the chain they form; --key signs it\n"
    "  check-pack DIR [--trust-key K]\n"
    "        verify a pack offline like check-bundle, and that the receipts\n"
    "        form the chain it states\n"
    "  sign-model MODEL --key KEY.pem [--out SIG]\n"
    "        write an OpenSSF Model Signing bundle for MODEL (every part of\n"
    "        a split GGUF) to MODEL.sig, or to SIG; deterministic ECDSA\n"
    "        (RFC 6979) with a PEM EC private key (SEC1 or PKCS#8,\n"
    "        unencrypted, P-256/384/521)\n"
    "  watermark-keygen OUT\n"
    "        write a new watermark key to OUT\n"
    "  detect FILE --key WMKEY [-m MODEL]\n"
    "        score FILE against the watermark key: a transcript record (no\n"
    "        -m) or a text (-m for its tokenizer). Exit 0 WATERMARKED, 2\n"
    "        NOT_DETECTED, 3 INSUFFICIENT\n";
static const char ATTEST_TAIL[] =
    "--trust-key K is the key's hex, sha256: plus the hex SHA-256 of its\n"
    "bytes, or a file holding either (keygen's output as written). Any\n"
    "other option is passed to the runner as given.\n";

// `runner attest <verb> ...`: the record, key, bundle and pack utilities,
// which need files and never a model. Each verb is a rewrite of the flags
// behind it (cli_expand_subcommand), so the flags' own checks and records
// are what runs.
static void usage_attest_to(FILE *f) {
    fprintf(f, "usage: runner attest <verb> [arguments] [options]\n\nverbs:\n%s\n%s",
            ATTEST_VERBS, ATTEST_TAIL);
}

static void usage_attest_verb_to(FILE *f, const char *verb) {
    size_t vl = strlen(verb);
    for (const char *p = ATTEST_VERBS; *p;) {
        const char *e = strchr(p, '\n') + 1;
        if (p[2] != ' ' && !strncmp(p + 2, verb, vl) && (p[2 + vl] == ' ' || p[2 + vl] == '\n')) {
            bool trust;
            fprintf(f, "usage: runner attest %.*s", (int)(e - p - 2), p + 2);
            const char *t = strstr(p, "--trust-key");
            trust = t && t < e;
            for (p = e; *p && p[2] == ' '; p = e) {
                e = strchr(p, '\n') + 1;
                fprintf(f, "%.*s", (int)(e - p), p);
            }
            if (trust) fprintf(f, "\n%s", ATTEST_TAIL);
            return;
        }
        p = e;
    }
}

// `runner train DATA -m MODEL ...`: AdamW LoRA training on the CPU, or on a
// CUDA GPU or (its weight products) the Apple GPU with --train-gpu. The short option names below are rewritten to
// the runner's training flags (cli_expand_subcommand).
static void usage_train_to(FILE *f) {
    fprintf(f,
        "usage: runner train DATA -m model.gguf [options]\n\n"
        "DATA is plain text (CRLF read as LF), or .jsonl lines\n"
        "{\"prompt\",\"completion\",\"weight\"} (with optional \"image\" or \"images\"\n"
        "when --mmproj is loaded)\n"
        "with the prompt masked from the loss (or \"prompt_tokens\" and\n"
        "\"completion_tokens\" id arrays, used as given). Deterministic by\n"
        "default: same data + seed -> byte-identical adapter, written beside\n"
        "a provenance record.\n\n"
        "options:\n"
        "  --vision-lora all|projector|off  with --mmproj: adapt ViT blocks and\n"
        "                 multimodal projector alongside the text backbone (all,\n"
        "                 the default), projector only, or freeze vision (off)\n"
        "  --dpo          DATA holds preference pairs {\"prompt\",\"chosen\",\n"
        "                 \"rejected\"}: DPO (arXiv 2305.18290) over the adapter;\n"
        "                 the reference policy is these same weights with the\n"
        "                 adapter bypassed, so it costs no second copy\n"
        "  --dpo-beta F   DPO beta, the reference-deviation weight (0.1)\n"
        "  --steps N      optimizer steps (100)\n"
        "  --lr F         learning rate (1e-4)\n"
        "  --ctx N        training context (128)\n"
        "  --out F        adapter GGUF to write (adapter-out.gguf)\n"
        "  --save-every N write a checkpoint every N steps (0: never)\n"
        "  --lora FILE    continue from this adapter instead of a fresh one\n"
        "  --lora-rank R  fresh-adapter rank when no --lora is given (8)\n"
        "  --lora-scale F multiply the adapter's trained alpha/r (1.0)\n"
        "  --eot          append the template's end-of-turn token to every\n"
        "                 completion (a jsonl line can set \"end_of_turn\")\n"
        "  --logprobs F   per step, one JSON line with the logprob of every\n"
        "                 completion token under the forward that step trains\n"
        "                 through (before its update)\n"
        "  --teacher DIR  distill instead of cross-entropy. DIR holds\n"
        "                 topk_idx.npy (int32) and topk_logp.npy (float32),\n"
        "                 each [lines, positions, k]: the teacher's top-k ids\n"
        "                 and natural-log probabilities for completion token p\n"
        "                 of line n. Loss: KL(teacher top-k + tail || student).\n"
        "                 Needs the id form of DATA\n"
        "  --lr-schedule constant|cosine --lr-warmup N --lr-floor F\n"
        "                 linear warmup over N steps, then a constant lr or a\n"
        "                 cosine down to F x --lr (0.1)\n"
        "  --batch N      N rows per optimizer step, the loss and gradient the\n"
        "                 mean over their positions\n"
        "  --weight-decay F  AdamW decoupled decay (0.01; 0 is plain Adam)\n"
        "  --resume CKPT  continue the run CKPT (an adapter --save-every\n"
        "                 wrote) left: its moments, step and next rows\n"
        "  --eval LABEL=ROWS[,TEACHER]  a held-out set (repeatable): at step\n"
        "                 0, every --eval-every N steps and the last, its mean\n"
        "                 loss and top-1 agreement, no update\n"
        "  --kill-at S --kill-metric LABEL --kill-min-rel R  at step S stop\n"
        "                 (exit 3) unless LABEL's loss fell by R from step 0\n"
        "  --stop-file F  after a step, if F exists: save and exit 75\n"
        "  --train-gpu    run supported weight products on CUDA or Metal.\n"
        "                 CUDA also runs the Gated DeltaNet recurrence.\n"
        "                 Adapter bytes can differ from a CPU run.\n"
        "  --gpu-budget BYTES  the device memory --train-gpu's weights may\n"
        "                 take (default: the free memory, or Metal's working\n"
        "                 set); which weights fit decides the adapter's bits,\n"
        "                 the record names it\n"
        "  --full         train every dense projection (attn q/k/v/o, ffn\n"
        "                 gate/up/down) of an F32 file, not an adapter: --out\n"
        "                 is a variant with the -m file's layout and every other\n"
        "                 byte unchanged; quantize it afterwards with --rewrite\n"
        "                 --quant. CPU only\n"
        "  --kv-f32       keep the training KV cache in f32 on the host.\n"
        "                 Works with CPU and Metal training products.\n"
        "                 Use --kv f32 for inference.\n"
        "  --unlearn REC  retrain without some rows (R17.9): the recipe of the\n"
        "                 training record REC, from -m, on DATA (REC's data,\n"
        "                 JSONL rows) with every line of --drop removed; the\n"
        "                 retained rows go to OUT.retained.jsonl and the record\n"
        "                 names what was dropped (runner attest unlearn)\n"
        "  --drop F       with --unlearn: the rows to remove, one JSONL line each\n"
        "  --sign-key F   sign the training record with the key in F\n\n"
        "Every other option (-m, -s, -t, -c, --chat-template, --model-pubkey,\n"
        "...) is the runner's own and passed through as given. The longer\n"
        "spellings --train DATA, --train-dpo DATA, --train-steps, --train-ctx,\n"
        "--train-out, --train-batch, --train-resume, --train-eval,\n"
        "--train-teacher, --train-logprobs, --train-eot, --train-gpu-budget,\n"
        "--train-full and --train-kv-f32\n"
        "are still accepted on the main command line.\n");
}

// What follows a usage error's own line. A script reads the end of the output,
// and the usage would put the error hundreds of lines above it (R10.19).
static void usage_pointer(void) { fputs("see runner --help\n", stderr); }


// --transcript capture: stream to stdout AND keep the exact bytes for the
// record (the transcript's output.text is what the terminal saw, verbatim)
typedef struct {
    char *buf;
    size_t n, cap;
    bool echo, failed;
} outcap_t;
static int outcap_cb(void *ud, const char *bytes, int n) {
    outcap_t *o = (outcap_t *)ud;
    if (n < 0 || (size_t)n > SIZE_MAX - o->n - 1) {
        o->failed = true;
    } else if (o->n + (size_t)n + 1 > o->cap) {
        size_t need = o->n + (size_t)n + 1;
        size_t cap = need <= (SIZE_MAX - 256) / 2
                   ? need * 2 + 256 : need;
        char *nb = realloc(o->buf, cap);
        if (nb) { o->buf = nb; o->cap = cap; }
        else o->failed = true;
    }
    if (!o->failed) {
        memcpy(o->buf + o->n, bytes, (size_t)n);
        o->n += (size_t)n;
        o->buf[o->n] = 0;
    }
    if (o->echo && n > 0) {
        fwrite(bytes, 1, (size_t)n, stdout);
        fflush(stdout);
    }
    return o->failed ? 1 : 0;
}

static int stdout_cb(void *ud, const char *bytes, int n) {
    (void)ud;
    fwrite(bytes, 1, n, stdout);
    fflush(stdout);
    return 0;
}

static int discard_cb(void *ud, const char *bytes, int n) {
    (void)ud; (void)bytes; (void)n;
    return 0;
}

// chat-mode display: thinking channels are shown between [thinking] markers
// instead of leaking the architecture's raw thinking tags
typedef struct {
    think_split ts;
    bool in_think;
} chat_out;

static int chat_emit(void *ud, int reasoning, const char *bytes, int n) {
    chat_out *c = ud;
    if (reasoning && !c->in_think)  { fputs("[thinking]\n", stdout);   c->in_think = true; }
    if (!reasoning && c->in_think)  { fputs("\n[/thinking]\n", stdout); c->in_think = false; }
    fwrite(bytes, 1, n, stdout);
    fflush(stdout);
    return 0;
}

static int chat_cb(void *ud, const char *bytes, int n) {
    chat_out *c = ud;
    return think_feed(&c->ts, bytes, n, chat_emit, c);
}

// --fit: what a GGUF would cost on this machine, from its HEADER alone.
//
// The point is to answer "should I download this" before spending the
// bandwidth, so it reads through gguf_open_header() and works on a file that
// is only a few megabytes of header. It does NOT fetch anything: the runner
// does not speak HTTP and a fit check is not a reason to teach it. The README
// documents the ranged-read one-liner that turns a URL into a header file.
static void fit_gib(char *buf, size_t n, uint64_t bytes) {
    snprintf(buf, n, "%.2f GiB", (double)bytes / (double)(1ull << 30));
}

#ifndef RUNNER_GPU_METAL
// CUDA declines latent experts and variable expert widths even when the experts stay on the host.
static const char *fit_nh_moe_cpu_why(gguf_file *g, const char *arch) {
    char key[96];
    snprintf(key, sizeof key, "%s.moe_latent_size", arch);
    if (gguf_get_u32(g, key, 0) > 0)
        return "LatentMoE (the routed experts at a latent width between "
               "ffn_latent_down and ffn_latent_up) has no device path";
    snprintf(key, sizeof key, "%s.expert_feed_forward_length", arch);
    gguf_kv *kv = gguf_get(g, key);
    uint32_t w = 0;
    for (uint64_t i = 0; kv && kv->type == GGUF_T_ARR && i < kv->arr_n; i++) {
        uint32_t v = gguf_get_u32_idx(g, key, i, 0);
        if (v && w && v != w)
            return "per-layer expert widths have no device path";
        if (v) w = v;
    }
    return NULL;
}

#endif

// ---- --info fit --format json (R10.32; MANUAL "Fit check as JSON") ----
// The JSON is written from the same computed fit as the text report: the
// model_fit the planner filled, the decisions model_fit_decide draws from it,
// and the few facts run_fit_check derives beside it (fit_view).
#if defined(RUNNER_GPU_CUDA)
#define FIT_GPU_BACKEND "cuda"
#elif defined(RUNNER_GPU_METAL)
#define FIT_GPU_BACKEND "metal"
#else
#define FIT_GPU_BACKEND "gpu"
#endif
static const char *const fit_kv_code[4] = { "f16", "q8", "k8v4", "fp4" };

typedef struct {
    const char *cpu_why;      // the load runs on the CPU for this reason, or NULL
    const char *gpu_name;     // the GPU this fit saw, or NULL (none, or --gpu off)
    uint64_t    headroom;     // the device budget's headroom (gpu_offload_budget)
    bool        host_experts, host_default;
    int         full;         // model_fit_full_offload's format, -1 for none
    uint32_t    split;        // split.count, 0 for a single file
} fit_view;

static const char *fit_verdict_code(model_fit_verdict_code c) {
    switch (c) {
    case FIT_FITS:         return "fits";
    case FIT_FITS_WITH_KV: return "fits_with_kv";
    case FIT_PAGES:        return "pages";
    case FIT_MTP_PARTIAL_SPLIT: return "will_not_load";
    case FIT_UNKNOWN:      break;
    }
    return "unknown";
}

// one plan's decision: the host RAM it needs against the host RAM available
static void fit_json_decision(fj *w, model_fit_decision d) {
    const bool sized = d.code != FIT_UNKNOWN && d.code != FIT_MTP_PARTIAL_SPLIT && d.kv_format >= 0;
    fj_str(w, "code", fit_verdict_code(d.code));
    fj_str(w, "kv_format", d.kv_format >= 0 ? fit_kv_code[d.kv_format] : NULL);
    fj_u64_or_null(w, "required_host_bytes", sized, d.required_bytes);
    fj_u64_or_null(w, "available_host_bytes", d.budget_bytes > 0, d.budget_bytes);
    fj_i64_or_null(w, "spare_host_bytes", sized, fj_spare(d.budget_bytes, d.required_bytes));
}

// the header read's refusal (the diagnostic itself went to stderr)
static void fit_json_header_refusal(fj *w, const gguf_header_error *e) {
    char msg[160];
    const char *code = "unreadable";
    snprintf(msg, sizeof msg, "the GGUF header cannot be read");
    switch (e->code) {
    case GGUF_HEADER_INVALID_SPLIT:
        code = "invalid_split";
        snprintf(msg, sizeof msg, "the split set's part names or counts do not agree");
        break;
    case GGUF_HEADER_UNREADABLE_PART:
        code = "missing_part";
        snprintf(msg, sizeof msg, "part %u of %u cannot be read", e->part, e->part_count);
        break;
    case GGUF_HEADER_INCONSISTENT_PART:
        code = "inconsistent_part";
        snprintf(msg, sizeof msg, "part %u of %u does not belong to this split set", e->part, e->part_count);
        break;
    case GGUF_HEADER_NO_MEMORY:
        code = "no_memory";
        snprintf(msg, sizeof msg, "out of memory reading the header");
        break;
    case GGUF_HEADER_OK:
    case GGUF_HEADER_UNREADABLE:
        break;
    }
    fj_refusal(w, "will_not_load", code, msg, e->part, e->part_count);
}

// R3.50: the KV line's qualification, in the words both reports print;
// returns its note code, or NULL when the file has none
static const char *fit_ring_note(const model_fit *f, char *msg, size_t n) {
    bool ringed = false;
    for (int k = 0; f->gpu && k < 4; k++) ringed |= f->gpu_layers[k] >= 0 && f->kv_ring[k];
    if (ringed) {
        snprintf(msg, n, "KV is the flat cache; a split marked \"with the KV ring\" "
                 "charges the %d sliding-window layers %d rows each, as a load does when "
                 "the weights and the flat cache do not fit (--kv-ring auto)",
                 f->n_swa_layers, f->kv_ring_rows);
        return "kv_ring_charged";
    }
    if (!f->swa) return NULL;
    const char *ring_src = NULL;
    int fit_batch = f->n_batch > f->n_ctx ? f->n_ctx : f->n_batch;
    if (f->kv_ring_rows == 0 && model_kv_ring_resolve(f->kv_ring_mode, &ring_src) == KV_RING_ON) {
        snprintf(msg, n, "KV is the flat cache; %s requested the KV ring, but at ctx %d "
                 "with batch %d it cannot form (needs window + batch < ctx)",
                 ring_src, f->n_ctx, fit_batch);
        return "kv_ring_cannot_form";
    }
    snprintf(msg, n, "KV is the flat cache; a load turns on the KV ring "
             "(--kv-ring auto) when the weights and this cache do not fit, "
             "giving sliding-window layers only their window");
    return "kv_ring_possible";
}

// R22.16 PR 4: QSA paged K/V note, shared between text and JSON fit reports.
static const char *fit_qsa_note(const model_fit *f, char *msg, size_t n) {
    if (!f->qsa) return NULL;
    bool paged = false;
    int sr = 0;
    uint64_t sb = 0;
    for (int k = 0; f->gpu && k < 4; k++) {
        if (f->gpu_layers[k] >= 0 && f->qsa_paged[k]) {
            paged = true;
            if (!sr) { sr = f->qsa_stage_rows[k]; sb = f->qsa_stage_bytes[k]; }
        }
    }
    if (!paged) return NULL;
    char stgb[32], ibuf[32];
    fit_gib(stgb, sizeof stgb, sb);
    fit_gib(ibuf, sizeof ibuf, f->qsa_index_bytes);
    snprintf(msg, n, "a split marked \"with paged QSA K/V\" holds the sparse-attention "
             "K/V rows in host RAM and stages up to %d kept rows (%s) in VRAM per layer, "
             "with %s of QSA index keys on device and host (VRAM budget %.2f GB)",
             sr, stgb, ibuf, f->gpu_budget / 1e9);
    return "qsa_kv_paged";
}

#define FIT_NOTE_SPARSE "the verdict uses the hot set; a sparse MoE runs usefully while the file exceeds RAM"
#define FIT_NOTE_GATHERED "the verdict excludes the full row-gathered table; allow extra RAM for touched rows, " \
                          "scratch and other processes"
#define FIT_NOTE_QWEN4 "Qwen4 inference on this device route is gated in this build; checked exports run up to 33,215 tokens on CPU (--gpu off) and CUDA"
#define FIT_NOTE_QWEN4_GEOMETRY "Qwen4 inference is gated for this file: its geometry is not one checked against the publisher's reference"
#define FIT_NOTE_MTP_F32 "the CUDA MTP plan for --kv f32 is not modelled; the split estimates are for other cache formats"

static void fit_mtp_partial_reason(const model_fit *f, model_fit_decision d, char *msg, size_t n) {
    snprintf(msg, n, "MTP on CUDA requires full offload, but --kv %s fits only %d of %d layers "
             "on the GPU. Try fewer --parallel slots, a smaller -c, --gpu off, "
             "or omit --mtp (or --mtp-file).",
             fit_kv_code[d.kv_format], f->gpu_layers[d.kv_format], f->n_layer);
}

static void fit_json_report(fj *w, const model_fit *f, const fit_view *v, int n_ctx_want,
                            const model_params *mp, const model_train_workspace *training) {
    const uint64_t slots = (uint64_t)f->n_seq;
    fj_obj(w, "model");
    fj_str(w, "architecture", f->arch);
    fj_i64(w, "layers", f->n_layer);
    fj_i64_or_null(w, "experts", f->n_expert > 0, f->n_expert);
    fj_i64_or_null(w, "experts_used", f->n_expert > 0, f->n_expert_used);
    fj_bool(w, "sparse", f->sparse);
    fj_i64(w, "nextn_blocks_declared", f->n_mtp);
    fj_bool(w, "nextn_blocks_charged", f->n_mtp > 0 && f->mtp);
    fj_u64(w, "split_parts", v->split > 1 ? v->split : 1);
    fj_end(w);

    fj_obj(w, "context");
    fj_i64_or_null(w, "requested", n_ctx_want > 0, n_ctx_want);
    fj_i64(w, "effective", f->n_ctx);
    fj_i64_or_null(w, "trained", f->train_ctx > 0, f->train_ctx);
    fj_i64_or_null(w, "cap", f->ctx_cap > 0, f->ctx_cap);
    fj_end(w);

    const uint64_t kv[4] = { f->kv_f16, f->kv_q8, f->kv_k8v4, f->kv_fp4 };
    fj_obj(w, "estimate");
    fj_u64(w, "weights_bytes", f->weights);
    fj_u64(w, "hot_set_bytes", f->hot);
    fj_u64(w, "cpu_matvec_scratch_bytes", f->cpu_mv_bytes);
    if (f->qwen4_metal_workspace)
        fj_u64(w, "qwen4_metal_workspace_bytes", f->qwen4_metal_workspace * slots);
    if (f->metal_mtp_workspace)
        fj_u64(w, "metal_mtp_workspace_bytes", f->metal_mtp_workspace * slots);
    fj_u64_or_null(w, "row_gathered_bytes", f->gathered > 0, f->gathered);
    fj_u64(w, "slots", slots);
    fj_obj(w, "kv_flat_bytes");
    for (int k = 0; k < 4; k++) fj_u64_or_null(w, fit_kv_code[k], k == FIT_KV_F16 || kv[k], kv[k] * slots);
    fj_end(w);
    if (training->total) {
        fj_obj(w, "training");
        fj_i64(w, "window", training->window);
        fj_u64(w, "activation_tape_bytes", training->activation_tape);
        fj_u64(w, "ple4_tape_bytes", training->ple_tape);
        fj_u64(w, "qsa_tape_bytes", training->qsa_tape);
        fj_u64(w, "scratch_bytes", training->scratch);
        fj_u64(w, "adapter_bytes", training->adapter);
        if (training->kv_form) fj_u64(w, "kv_naive_form_bytes", training->kv_form);
        fj_u64(w, "workspace_bytes", training->total);
        fj_end(w);
    }
    fj_end(w);

    fj_obj(w, "machine");
    fj_u64_or_null(w, "available_ram_bytes", f->available > 0, f->available);
    fj_str(w, "gpu", v->gpu_name);
    fj_end(w);

    const model_fit_decision host = model_fit_decide(f, false);
    const model_fit_decision dev = model_fit_decide(f, true);
    const model_fit_decision used = f->gpu ? dev : host;
    const bool mtp_refused = used.code == FIT_MTP_PARTIAL_SPLIT;
    const bool sized = used.code != FIT_UNKNOWN && !mtp_refused && used.kv_format >= 0;
    char mtp_reason[240];
    if (mtp_refused) fit_mtp_partial_reason(f, used, mtp_reason, sizeof mtp_reason);
    fj_obj(w, "verdict");
    fj_str(w, "code", fit_verdict_code(used.code));
    fj_str(w, "plan", f->gpu || f->metal_mode ? "device" : "host");
    fj_str(w, "kv_format", used.kv_format >= 0 ? fit_kv_code[used.kv_format] : NULL);
    fj_i64_or_null(w, "spare_bytes", sized, fj_spare(used.budget_bytes, used.required_bytes));
    fj_end(w);
    if (mtp_refused) {
        fj_obj(w, "refusal");
        fj_str(w, "code", "mtp_partial_split");
        fj_str(w, "message", mtp_reason);
        fj_null(w, "part");
        fj_null(w, "part_count");
        fj_end(w);
    }

    fj_obj(w, "plans");
    fj_obj(w, "host");
    fit_json_decision(w, host);
    fj_end(w);
    if (f->metal_mode) {
        // The working set limits which layers are wrapped. Their bytes
        // already count towards the host verdict on this one memory pool.
        fj_obj(w, "device");
        fit_json_decision(w, host);
        fj_obj(w, "placement");
        fj_str(w, "backend", "metal");
        fj_str(w, "device", v->gpu_name);
        fj_str(w, "memory", "unified");
        fj_str(w, "mode", f->metal_mode);
        fj_u64(w, "budget_bytes", f->gpu_budget);
        fj_null(w, "scratch_and_headroom_bytes");
        fj_null(w, "headroom_bytes");
        if (!strcmp(f->metal_mode, "mixed")) {
            fj_null(w, "per_kv_format");
        } else {
            fj_obj(w, "per_kv_format");
            for (int k = 0; k < 4; k++) {
                if (f->gpu_layers[k] < 0) { fj_null(w, fit_kv_code[k]); continue; }
                fj_obj(w, fit_kv_code[k]);
                fj_i64(w, "gpu_layers", f->gpu_layers[k]);
                fj_i64(w, "layers", f->n_layer);
                fj_null(w, "kv_ring");
                fj_u64(w, "host_bytes", f->hot + f->cpu_mv_bytes +
                       (kv[k] + f->qsa_index_bytes + f->metal_mtp_workspace) * slots);
                fj_null(w, "device_bytes");
                fj_null(w, "device_weight_bytes");
                fj_end(w);
            }
            fj_end(w);
        }
        fj_null(w, "full_offload_kv_format");
        fj_null(w, "experts_on_host");
        fj_end(w);
        fj_end(w);
    } else if (!f->gpu) {
        fj_null(w, "device");
    } else {
        fj_obj(w, "device");
        fit_json_decision(w, dev);
        fj_obj(w, "placement");
        fj_str(w, "backend", FIT_GPU_BACKEND);
        fj_str(w, "device", v->gpu_name);
        fj_u64(w, "budget_bytes", f->gpu_budget);
        fj_u64(w, "scratch_and_headroom_bytes", f->gpu_fixed);
        fj_u64(w, "headroom_bytes", v->headroom);
        {
            int vfmt = (f->requested_kv >= FIT_KV_F16 && f->requested_kv <= FIT_KV_FP4)
                     ? f->requested_kv : -1;
            if (vfmt >= 0 && f->vmm_on[vfmt] && f->vmm_gran > 0) {
                fj_bool(w, "vmm_enabled", true);
                fj_u64(w, "vmm_granularity_bytes", f->vmm_gran);
                fj_u64(w, "vmm_physical_bytes", f->vmm_phys[vfmt]);
                fj_u64(w, "vmm_va_reserved_bytes", f->vmm_va[vfmt]);
            }
        }
        fj_obj(w, "per_kv_format");
        for (int k = 0; k < 4; k++) {
            if (f->gpu_layers[k] < 0) { fj_null(w, fit_kv_code[k]); continue; }
            fj_obj(w, fit_kv_code[k]);
            fj_i64(w, "gpu_layers", f->gpu_layers[k]);
            fj_i64(w, "layers", f->n_layer);
            fj_bool(w, "kv_ring", f->kv_ring[k]);
            if (f->qsa) fj_bool(w, "qsa_paged", f->qsa_paged[k]);
            fj_u64(w, "host_bytes", f->host_need[k]);
            fj_u64(w, "device_bytes", f->gpu_used[k]);
            fj_u64(w, "device_weight_bytes", f->gpu_weights[k]);
            fj_end(w);
        }
        fj_end(w);
        fj_str(w, "full_offload_kv_format", v->full > 0 ? fit_kv_code[v->full] : NULL);
        const bool partial = f->sparse && mp->cpu_moe && mp->cpu_moe_layers != CPU_MOE_ALL;
        fj_str(w, "experts_on_host", !partial && f->sparse && v->host_experts
                                     ? (v->host_default ? "default" : "cpu_moe") : NULL);
        fj_end(w);
        fj_end(w);
    }
    fj_end(w);

    fj_arr(w, "gates");
    if (mtp_refused) {
        fj_obj(w, NULL);
        fj_str(w, "code", "mtp_partial_split");
        fj_str(w, "message", mtp_reason);
        fj_end(w);
    }
    if (f->inference_gated) {
        fj_obj(w, NULL);
        fj_str(w, "code", "qwen4_unverified");
        fj_str(w, "switch", "RUNNER_ALLOW_UNVERIFIED_QWEN4=1");
        fj_i64_or_null(w, "context_cap", f->ctx_cap > 0, f->ctx_cap);
        fj_str(w, "message", f->inference_gated_geometry ? FIT_NOTE_QWEN4_GEOMETRY : FIT_NOTE_QWEN4);
        fj_end(w);
    }
    fj_end_arr(w);

    fj_arr(w, "notes");
    if (f->gpu && f->mtp && f->requested_kv < 0) fj_note(w, "mtp_kv_unmodelled", FIT_NOTE_MTP_F32);
    if (v->cpu_why && v->gpu_name) fj_note(w, "runs_on_cpu", v->cpu_why);
    if (!f->available) fj_note(w, "available_ram_unknown", "available RAM could not be read, so this is sizes only");
    if (f->gpu && f->sparse && mp->cpu_moe && mp->cpu_moe_layers != CPU_MOE_ALL)
        fj_note(w, "cpu_moe_partial", mp->cpu_moe_layers == CPU_MOE_AUTO
                ? "the device plan sizes a full offload; this load keeps the expert banks the budget leaves "
                  "out on the host, so the GPU holds less and RAM more than shown"
                : "the device plan sizes a full offload; this load keeps the deepest expert banks on the "
                  "host, so the GPU holds less and RAM more than shown");
    if (f->sparse) fj_note(w, "sparse_hot_set", FIT_NOTE_SPARSE);
    if (f->gathered) fj_note(w, "row_gathered_excluded", FIT_NOTE_GATHERED);
    char rn[400];
    const char *ring = fit_ring_note(f, rn, sizeof rn);
    if (ring) fj_note(w, ring, rn);
    char qn[400];
    const char *qsa = fit_qsa_note(f, qn, sizeof qn);
    if (qsa) fj_note(w, qsa, qn);
    fj_end_arr(w);
}

static int fit_check(const char *path, int n_ctx_want, const model_params *mp, int n_seq,
                     int train_window, int rank, fj *w);

// --info fit / --fit: the text report, or with `json` the one JSON object on
// stdout; the exit status is the text report's either way
static int run_fit_check(const char *path, int n_ctx_want,
                         const model_params *mp, int n_seq, int train_window, int rank, bool json) {
    if (!json) return fit_check(path, n_ctx_want, mp, n_seq, train_window, rank, NULL);
    fj w;
    fj_begin(&w, path);
    int rc;
    if (!path) {   // --info fit without -m: an input not given
        fj_refusal(&w, "unknown", "no_model", "--info fit estimates whether -m fits; give -m PATH", 0, 0);
        rc = 1;
    } else {
        rc = fit_check(path, n_ctx_want, mp, n_seq, train_window, rank, &w);
    }
    fj_finish(&w);
    if (!fj_emit(&w)) {
        fprintf(stderr, "error: out of memory writing the fit's JSON\n");
        return 1;
    }
    return rc;
}

static int fit_check(const char *path, int n_ctx_want, const model_params *mp, int n_seq,
                     int train_window, int rank, fj *w) {
    gguf_file g;
    gguf_header_error herr;
    if (!gguf_open_header_with_error(&g, path, &herr)) {   // already reported why
        if (w) fit_json_header_refusal(w, &herr);
        return 1;
    }
    // inkling2_loop and nemochonk: their own engines' parts, not the llama-style KV formats and split
    if (!strcmp(gguf_get_str(&g, "general.architecture", ""), "inkling2_loop")) {
        int rc = model_inkling2_fit_print(&g, path, n_ctx_want, mp, n_seq, w);
        gguf_close(&g);
        return rc;
    }
    if (!strcmp(gguf_get_str(&g, "general.architecture", ""), "nemochonk")) {
        int rc = model_nemochonk_fit_print(&g, path, n_ctx_want, mp, n_seq, w);
        gguf_close(&g);
        return rc;
    }
    if (!strcmp(gguf_get_str(&g, "general.architecture", ""), "kimi")) {
        int rc = model_kimi_fit_print(&g, path, n_ctx_want, mp, n_seq, w);
        gguf_close(&g);
        return rc;
    }

    model_fit f;
    if (!model_fit_report(&g, n_ctx_want, mp->n_batch, mp->mtp, mp->mtp_path, mp->gpu_mode, &f)) {
        // the loader's plan refused the header: that is the answer (R6.68.29),
        // exit 1 as for any file the fit cannot clear for a load
        if (f.refused[0] && w) {
            fj_refusal(w, "will_not_load", "loader_refuses", f.refused, 0, 0);
        } else if (f.refused[0]) {
            printf("fit: %s\n  verdict       WILL NOT LOAD — the loader refuses this file: %s\n",
                   path, f.refused);
        } else {
            fprintf(stderr, "error: %s does not carry the geometry a fit check "
                            "needs (architecture, block_count, head counts)\n", path);
            if (w) fj_refusal(w, "will_not_load", "no_geometry", "the file does not carry the geometry a "
                              "fit check needs (architecture, block_count, head counts)", 0, 0);
        }
        gguf_close(&g);
        return 1;
    }
    // --parallel N: every slot pays its own KV cache (and device scratch),
    // the weights are shared, the same bill the server's load makes
    f.n_seq = n_seq > 1 ? n_seq : 1;
    int pool_threads = mp->n_threads;
    if (f.n_seq > 1)
        pool_threads = tpool_shared_threads(pool_threads, f.n_seq, plat_cpu_count(), 0);
    else if (mp->cpu_fallback_threads > 0 && f.sparse && pool_threads > 32)
        pool_threads = 32;
    f.cpu_mv_bytes = model_mv_scratch_bytes(&g, pool_threads);
    f.requested_kv = mp->kv_f32 ? -1 : mp->kv_fp4 ? FIT_KV_FP4 : mp->kv_split ? FIT_KV_K8V4
                                  : mp->kv_q8 ? FIT_KV_Q8 : FIT_KV_F16;
    // A discrete GPU holds the leading layers, so RAM only has to hold the
    // rest: answering from RAM alone told an RTX 3070 box that an 8B model
    // it serves with 35 of 40 layers on the card would page every token.
    char gname[128] = "";
    uint64_t gbudget = 0, gheadroom = 0;
    bool gpu_seen = false;
    // a family the loader never puts on a GPU fits from RAM, as it loads
    char akey[96];
    const char *farch = gguf_get_str(&g, "general.architecture", "");
    snprintf(akey, sizeof akey, "%s.attention.group_norm_groups", farch);
    const char *cpu_why = model_gpu_cpu_only_why(farch, (int)gguf_get_u32(&g, akey, 1));
    char wwhy[192];
    if (!cpu_why) cpu_why = model_gpu_weights_why(farch, &g, wwhy, sizeof wwhy, mp->gpu_layers_override, f.n_layer);
#ifndef RUNNER_GPU_METAL
    if (!cpu_why && arch_find(farch)->id == ARCH_NEMOTRON_H_MOE) cpu_why = fit_nh_moe_cpu_why(&g, farch);
#endif
    // a router past the device's caps keeps its experts off the device, in the
    // load's words (R6.68.67); --cpu-moe keeps them on the host anyway
    if (!cpu_why && f.route_why[0] && !mp->cpu_moe) cpu_why = f.route_why;
    // an odd attention head width, in the load's words (R6.68.112)
    if (!cpu_why && f.head_why[0]) cpu_why = f.head_why;
    if (!cpu_why && f.nh_metal_declined)
        cpu_why = "Metal does not support this Nemotron-H MoE layout or weight type";
    // gpu_mtp_bound requires full offload. A host head still needs its KV rows.
    if (cpu_why || (mp->gpu_layers_override > 0 && mp->gpu_layers_override < f.n_layer))
        f.metal_mtp_workspace = 0;
    // R3.50: the KV ring the load would turn on (f.n_batch was set in
    // model_fit_report by the load's own batch rule)
    f.kv_ring_mode = mp->kv_ring;
    f.has_lora = mp->lora_path != NULL || mp->fit_adapter_count > 0;
    f.cpu_moe_req = mp->cpu_moe;
    f.cpu_moe_layers_req = mp->cpu_moe_layers;
    // R3.58: a load that keeps every expert bank on the host (--cpu-moe, or
    // nemotron_h_moe's CUDA default, model.c model_default_placement) is
    // charged as that load charges it. --cpu-moe N and auto keep only some
    // banks on the host and are not modelled; the note below says so.
    bool host_experts = false, host_default = false;
#ifdef RUNNER_GPU_CUDA
    // the load's own rule over the fit's plan (model_moe_router_host_default,
    // R6.68.78); it was restated here from the header and missed a group limit
    host_default = !mp->cpu_moe && f.moe_host_default;
    host_experts = host_default || (mp->cpu_moe && mp->cpu_moe_layers == CPU_MOE_ALL);
#endif
    if (mp->gpu_mode != GPU_OFF && !cpu_why && (gpu_seen = gpu_available(gname, sizeof gname)) &&
        gpu_offload_budget(mp->reserve_vram_pct, &gbudget, &gheadroom)) {
        const char *cc = gpu_compute_capability();
        if (cc && *cc) f.gpu_cc_major = atoi(cc);
        model_fit_gpu(&g, &f, gbudget, gheadroom, mp->gpu_layers_override, host_experts);
    }
#ifdef RUNNER_GPU_METAL
    if (gpu_seen && !cpu_why) {
        model_fit_metal(&g, &f, mp->gpu_layers_override);
        if (f.metal_reason[0]) cpu_why = f.metal_reason;
    }
#endif
    if (getenv("RUNNER_DEBUG_VRAM")) model_fit_print_geometry(&g, &f);
    // the loader's own line has the same two figures (cuda.c, gpu-split)
    if (f.gpu && getenv("RUNNER_DEBUG_VRAM")) {
        if (mp->kv_f32) {
            fprintf(stderr, "fit: f32: not modelled\n");
        } else {
            int dk = mp->kv_fp4 ? 3 : mp->kv_split ? 2 : mp->kv_q8 ? 1 : 0;
            static const char *const kname[4] = { "f16", "q8", "k8v4", "fp4" };
            uint64_t dfix = f.gpu_fixed_k[dk] ? f.gpu_fixed_k[dk] : f.gpu_fixed;
            fprintf(stderr, "fit: (bytes: fixed %llu, headroom %llu)\n",
                    (unsigned long long)dfix, (unsigned long long)gheadroom);
            fprintf(stderr, "fit: (bytes: instance_raw %llu, allowance %llu, batch %llu)\n",
                    (unsigned long long)f.gpu_inst_raw, (unsigned long long)f.gpu_inst_allow,
                    (unsigned long long)f.gpu_batch_charge);
            // the split's own figures, beside the loader's gpu-split line
            fprintf(stderr, "fit: (bytes: used %llu, weights %llu, layers %d)\n",
                    (unsigned long long)f.gpu_used[dk], (unsigned long long)f.gpu_weights[dk],
                    f.gpu_layers[dk]);
            fprintf(stderr, "fit: %s G=%d/%d used=%.3fGB budget=%.3fGB ring=%d (%d rows on %d layers) "
                            "qsa_paged=%d (stage %d rows)\n",
                    kname[dk], f.gpu_layers[dk], f.n_layer, f.gpu_used[dk] / 1e9, f.gpu_budget / 1e9,
                    (int)f.kv_ring[dk], f.kv_ring_rows, f.n_swa_layers,
                    (int)f.qsa_paged[dk], f.qsa_stage_rows[dk]);
        }
    }

    model_train_workspace training = {0};
    if (!strcmp(f.arch, "qwen4exp") && !mp->mtp && !mp->mtp_path &&
        !mp->kv_q8 && !mp->kv_split && !mp->kv_fp4) {
        int window = train_window < f.n_ctx ? train_window : f.n_ctx;
        int batch = mp->n_batch > 0 ? mp->n_batch : model_batch_default(GPU_OFF, plat_ram_bytes());
        if (batch > f.n_ctx) batch = f.n_ctx;
        if (!model_fit_qwen4_train(&g, window, batch, rank, &training))
            training.total = 0;
    } else if (!strcmp(f.arch, "deepseek2") && !mp->kv_q8 && !mp->kv_split && !mp->kv_fp4) {
        // a training load takes the naive MLA form: its workspace and the KV that form adds
        int window = train_window < f.n_ctx ? train_window : f.n_ctx;
        int batch = mp->n_batch > 0 ? mp->n_batch : model_batch_default(GPU_OFF, plat_ram_bytes());
        if (batch > f.n_ctx) batch = f.n_ctx;
        if (!model_fit_mla_train(&g, window, batch, rank, f.n_ctx, mp->kv_f32, &training))
            training.total = 0;
    }
    if (w) {
        // the text's own probe, for a load the CPU keeps (its gpu line)
        if (!gpu_seen && cpu_why && mp->gpu_mode != GPU_OFF) gpu_seen = gpu_available(gname, sizeof gname);
        const fit_view v = {
            .cpu_why = cpu_why, .gpu_name = gpu_seen && gname[0] ? gname : NULL, .headroom = gheadroom,
            .host_experts = host_experts, .host_default = host_default,
            .full = mp->gpu_layers_override > 0 ? -1 : model_fit_full_offload(&f),
            .split = gguf_get_u32(&g, "split.count", 0),
        };
        fit_json_report(w, &f, &v, n_ctx_want, mp, &training);
        gguf_close(&g);
        return model_fit_decide(&f, f.gpu).code == FIT_MTP_PARTIAL_SPLIT ? 1 : 0;
    }
    char wb[32], h[32], kf[32], kq[32], av[32];
    const uint64_t slots = (uint64_t)f.n_seq;
    fit_gib(wb, sizeof wb, f.weights);
    fit_gib(h, sizeof h, f.hot);
    fit_gib(kf, sizeof kf, f.kv_f16 * slots);
    fit_gib(kq, sizeof kq, f.kv_q8 * slots);
    char k4[32], k84[32];
    fit_gib(k4, sizeof k4, f.kv_fp4 * slots);
    fit_gib(k84, sizeof k84, f.kv_k8v4 * slots);
    fit_gib(av, sizeof av, f.available);

    uint32_t split = gguf_get_u32(&g, "split.count", 0);
    printf("fit: %s\n", path);
    printf("  model         %s, %d layers", f.arch, f.n_layer);
    if (f.sparse) printf(", MoE %d experts, %d used", f.n_expert, f.n_expert_used);
    // R3.45: a declared NextN/MTP block is not a layer of the trunk; it holds
    // rows and device memory only when --mtp binds it, as a load does
    if (f.n_mtp > 0)
        printf(", %d NextN/MTP block%s %s", f.n_mtp, f.n_mtp > 1 ? "s" : "",
               f.mtp ? "charged (--mtp)" : "not charged (pass --mtp to draft from it)");
    printf("\n");
    // the header read covers every part of a split set (gguf_open_header),
    // so the figures below are the whole model's, from whichever part was named
    if (split > 1)
        printf("  parts         %u files; the sizes below are the whole set's\n", split);
    printf("  weights       %s\n", wb);
    printf("  CPU matvec scratch %.2f MiB (one worker pool)\n", f.cpu_mv_bytes / 1048576.0);
    if (f.qwen4_metal_workspace)
        printf("  Qwen4 Metal workspace %.2f MiB (%d slots)\n",
               f.qwen4_metal_workspace * f.n_seq / 1048576.0, f.n_seq);
    if (f.metal_mtp_workspace)
        printf("  Metal MTP head workspace %.2f MiB (%d slots)\n",
               f.metal_mtp_workspace * f.n_seq / 1048576.0, f.n_seq);
    if (training.total && training.kv_form)
        printf("  CPU LoRA training workspace %llu bytes at %d tokens, including %llu extra bytes "
               "for expanded MLA at the requested KV precision\n",
               (unsigned long long)training.total, training.window, (unsigned long long)training.kv_form);
    else if (training.total)
        printf("  CPU LoRA training workspace %llu bytes at %d tokens, in addition to the model and KV\n",
               (unsigned long long)training.total, training.window);
    if (f.n_seq > 1)
        printf("  slots         %d (--parallel): the weights once, a KV cache "
               "per slot; the cache below is all of them\n", f.n_seq);
    if (f.gathered) {
        char gathered[32];
        fit_gib(gathered, sizeof gathered, f.gathered);
        printf("  hot set       %s  (weights streamed per token%s)\n", h,
               f.sparse ? ", including only routed experts" : "");
        printf("  row-gathered  %s  (per-layer token embedding; read by row)\n", gathered);
    } else if (f.sparse)
        printf("  hot set       %s  (only the routed experts a token actually "
               "uses)\n", h);
    printf("  kv cache      %s at ctx %d, f16", kf, f.n_ctx);
    if (f.kv_q8) printf("   |  %s with --kv q8", kq);
    else         printf("   |  --kv q8 unavailable (head_dim is not a multiple of 32)");
    if (f.kv_k8v4) printf("   |  %s with --kv k8v4", k84);
    if (f.kv_fp4) printf("   |  %s with --kv fp4", k4);
    else          printf("   |  --kv fp4 unavailable (head_dim is not a multiple of 16)");
    printf("\n");
    if (f.available) printf("  available RAM %s right now\n", av);
    else             printf("  available RAM unknown on this platform\n");
    static const char *const kvname[4] = { "f16", "--kv q8", "--kv k8v4", "--kv fp4" };
    if (cpu_why && mp->gpu_mode != GPU_OFF && gpu_available(gname, sizeof gname))
        printf("  gpu           %s present, but the load runs on the CPU: %s\n", gname, cpu_why);
    if (f.metal_mode) {
        printf("  gpu           %s, Metal %s (unified memory, %.2f GiB working set)\n",
               gname, f.metal_mode, (double)f.gpu_budget / 1073741824.0);
        if (strcmp(f.metal_mode, "mixed"))
            for (int k = 0; k < 4; k++)
                if (f.gpu_layers[k] >= 0)
                    printf("                %s: %d of %d layers on Metal\n", kvname[k], f.gpu_layers[k], f.n_layer);
    }
    if (f.gpu) {
        char gb[32], fx[32];
        fit_gib(gb, sizeof gb, f.gpu_budget);
        fit_gib(fx, sizeof fx, f.gpu_fixed);
        printf("  gpu           %s, offload budget %s right now (%s of it for "
               "scratch, driver allowance and headroom%s)\n", gname, gb, fx,
               f.gpu_tc2_assumed ? "; TC2 assumed" : "");
        printf("  split        ");
        for (int k = 0, first = 1; k < 4; k++) {
            if (f.gpu_layers[k] < 0) continue;
            char hn[32];
            fit_gib(hn, sizeof hn, f.host_need[k]);
            // a sparse MoE's host figure is its hot set, not the bytes it maps
            printf("%s %s: %d of %d layers on the GPU%s%s, %s %sin RAM",
                   first ? "" : "  |", kvname[k], f.gpu_layers[k], f.n_layer,
                   f.kv_ring[k] ? " with the KV ring" : "",
                   f.qsa_paged[k] ? " with paged QSA K/V" : "", hn,
                   f.sparse ? "hot set " : "");
            first = 0;
        }
        printf("\n");
        // R3.63: the default cache leaves layers on the CPU and a smaller one
        // holds them all: say which, since a split is slower even one layer
        // short. Not under --gpu-layers, where the user set the split.
        int full = mp->gpu_layers_override > 0 ? -1 : model_fit_full_offload(&f);
        if (full > 0)
            printf("  full offload  %s puts all %d layers on the GPU at ctx %d; the default "
                   "cache holds %d. A split is slower even one layer short, and %s is a "
                   "compressed cache with a measured cost (MANUAL, --kv)\n",
                   kvname[full], f.n_layer, f.n_ctx, f.gpu_layers[0], kvname[full] + 5);
        // a --cpu-moe N or auto load keeps only some banks on the host (the
        // deepest N, or those the budget leaves out), which the split above
        // does not model: it sizes a full offload for them, as before R3.58
        if (f.sparse && mp->cpu_moe && mp->cpu_moe_layers != CPU_MOE_ALL)
            printf("  NOTE          the split above sizes a full offload; this load keeps %s on "
                   "the host, so the GPU holds less and RAM more than shown\n",
                   mp->cpu_moe_layers == CPU_MOE_AUTO ? "the expert banks the budget leaves out"
                                                      : "the deepest expert banks");
        else if (f.sparse && host_experts)
            printf("  experts       on the host, with their routing (%s); the GPU runs the rest\n",
                   host_default ? "the default for this router" : "--cpu-moe");
    }

    // the RAM-only lines below price every slot's cache (and QSA index when live), as the verdict does
    const uint64_t qsa_all = f.qsa_index_bytes * slots;
    const uint64_t kv_f16_all = f.kv_f16 * slots + qsa_all, kv_q8_all = f.kv_q8 * slots + qsa_all,
                   kv_fp4_all = f.kv_fp4 * slots + qsa_all;
    const char *fewer = f.n_seq > 1 ? ", fewer --parallel slots" : "";
    const uint64_t host_fixed = f.hot + f.cpu_mv_bytes +
        (f.qwen4_metal_workspace + f.metal_mtp_workspace) * f.n_seq;
    model_fit_decision decision = model_fit_decide(&f, f.gpu);
    printf("  verdict       %s", model_fit_verdict_text(decision));
    if (decision.code == FIT_MTP_PARTIAL_SPLIT) {
        char reason[240];
        fit_mtp_partial_reason(&f, decision, reason, sizeof reason);
        printf(" - %s\n", reason);
    } else if (f.gpu && f.mtp && f.requested_kv < 0) {
        printf(" - %s\n", FIT_NOTE_MTP_F32);
    } else if (f.gpu && f.available) {
        if (decision.code == FIT_FITS || decision.code == FIT_FITS_WITH_KV) {
            char slack[32];
            fit_gib(slack, sizeof slack, decision.budget_bytes - decision.required_bytes);
            printf(" — %d of %d layers on the GPU, %s of RAM to spare at ctx %d\n",
                   f.gpu_layers[decision.kv_format], f.n_layer, slack, f.n_ctx);
        } else {
            uint64_t least = decision.kv_format >= 0 ? decision.required_bytes : UINT64_MAX;
            char over[32];
            fit_gib(over, sizeof over, least - f.available);
            printf(" — %s more RAM than is available even with the smallest cache "
                   "and the GPU full. The CPU layers would page from disk.\n", over);
            printf("                fixes: a smaller quantization, a shorter -c%s, "
                   "or free GPU memory (another process may hold it)\n", fewer);
        }
    } else if (!f.available) {
        printf("\n                available RAM could not be read, so this is "
               "sizes only\n");
    } else if (decision.code == FIT_FITS) {
        char slack[32];
        fit_gib(slack, sizeof slack, decision.budget_bytes - decision.required_bytes);
        printf(" — %s to spare at ctx %d\n", slack, f.n_ctx);
    } else if (decision.code == FIT_FITS_WITH_KV && decision.kv_format == FIT_KV_Q8) {
        char over[32];
        fit_gib(over, sizeof over, host_fixed + kv_f16_all - f.available);
        printf(" — an f16 cache is %s over; q8 halves it\n", over);
    } else if (decision.code == FIT_FITS_WITH_KV && decision.kv_format == FIT_KV_K8V4) {
        char over[32];
        fit_gib(over, sizeof over, host_fixed + kv_q8_all - f.available);
        printf(" — a q8 cache is %s over; k8v4 (fp4 V) takes a quarter off it\n", over);
    } else if (decision.code == FIT_FITS_WITH_KV && decision.kv_format == FIT_KV_FP4) {
        char over[32];
        fit_gib(over, sizeof over, host_fixed + (kv_q8_all ? kv_q8_all : kv_f16_all) - f.available);
        printf(" — a q8 cache is %s over; fp4 halves it again\n", over);
    } else {
        char over[32];
        fit_gib(over, sizeof over, host_fixed + (kv_fp4_all ? kv_fp4_all : kv_q8_all ? kv_q8_all : kv_f16_all)
                                   - f.available);
        printf(" — %s over even with the smallest cache. Every token would "
               "page from disk.\n", over);
        printf("                fixes: a smaller quantization, a shorter -c%s, "
               "or --gpu-layers to split it\n", fewer);
    }
    if (f.inference_gated)
        printf("  note          %s\n", f.inference_gated_geometry ? FIT_NOTE_QWEN4_GEOMETRY : FIT_NOTE_QWEN4);
    if (f.sparse)
        printf("  note          %s\n", FIT_NOTE_SPARSE);
    if (f.gathered)
        printf("  note          %s\n", FIT_NOTE_GATHERED);
    // The KV line is each layer's own rows (model_fit_report), as the loader
    // allocates them; what a load can still do differently is the opt-in
    // ring, which gives sliding-window layers only their window.
    char rn[400];
    if (fit_ring_note(&f, rn, sizeof rn))
        printf("  note          %s\n", rn);
    char qn[400];
    if (fit_qsa_note(&f, qn, sizeof qn))
        printf("  note          %s\n", qn);

    gguf_close(&g);
    return decision.code == FIT_MTP_PARTIAL_SPLIT ? 1 : 0;
}

// --info recommend: the listed model files that fit this machine, by Dojo's rule
// (tools/runner-start.sh), so the two never disagree. A candidate is one listed
// (not planned) .gguf no larger than the RAM; it fits when its resident weights
// (the whole file, or the fit report's hot set for a by-row token table) are
// within a share of the RAM, half by default. Largest first; the roster is this
// build's (model_roster.h) unless --roster names one; offline, no header read.
typedef struct {
    const char *id, *repo, *name, *ref, *anchor;
    uint64_t total, resident;
    int parts;
} rec_entry;

static int rec_cmp(const void *a, const void *b) {
    const rec_entry *x = a, *y = b;
    if (x->resident != y->resident) return x->resident < y->resident ? 1 : -1;
    return strcmp(x->id, y->id);
}

static bool rec_listed(jv *row) {
    // the dormant tier field marks what the roster lists: everything but
    // the planned admissions, as Dojo reads it
    const char *t = jv_str(jv_get(row, "tier"), "");
    return !strcmp(t, "tier1") || !strcmp(t, "tier2");
}

static bool rec_text(jv *row) {
    jv *feats = jv_get(jv_get(row, "envelope"), "features");
    for (int i = 0; feats && feats->type == J_ARR && i < feats->n; i++)
        if (!strcmp(jv_str(feats->items[i], ""), "text")) return true;
    return false;
}

// The anchor's first sentence: up to the first ". " (or the end), at most
// 240 bytes, cut at a space when it runs on.
static void rec_sentence(const char *a, char *out, size_t cap) {
    const char *stop = strstr(a, ". ");
    size_t len = stop ? (size_t)(stop - a) + 1 : strlen(a);
    bool cut = false;
    if (len > 240) {
        len = 240;
        while (len > 0 && a[len] != ' ') len--;
        if (len == 0) len = 240;
        cut = true;
    }
    if (len + 5 > cap) { len = cap - 5; cut = true; }
    memcpy(out, a, len);
    if (cut) memcpy(out + len, " ...", 4), len += 4;
    out[len] = 0;
}

static int run_recommend(const char *roster_path, double memory_gib, double share) {
    char *owned = NULL;
    const char *text = MODEL_ROSTER_JSON;
    size_t len = sizeof MODEL_ROSTER_JSON - 1;
    if (roster_path) {
        owned = plat_read_file(roster_path, 64u << 20, &len);
        if (!owned) {
            fprintf(stderr, "error: --roster: cannot read %s\n", roster_path);
            return 1;
        }
        text = owned;
    }
    jv *doc = json_parse(text, len);
    free(owned);
    jv *rows = jv_get(doc, "rows");
    if (!rows || rows->type != J_ARR) {
        fprintf(stderr, "error: the model roster%s%s is not a roster (no \"rows\" array)\n",
                roster_path ? " " : "", roster_path ? roster_path : "");
        jv_free(doc);
        return 1;
    }
    uint64_t ram = memory_gib > 0 ? (uint64_t)(memory_gib * (double)(1ull << 30))
                                  : plat_ram_bytes();
    if (!ram) {
        fprintf(stderr, "error: this machine's RAM could not be read; give --memory GIB\n");
        jv_free(doc);
        return 1;
    }
    uint64_t bar = (uint64_t)((double)ram * share);
    rec_entry *e = calloc((size_t)rows->n + 1, sizeof *e);
    if (!e) { jv_free(doc); fprintf(stderr, "error: out of memory\n"); return 1; }
    int n_cand = 0, n_fit = 0;
    for (int i = 0; i < rows->n; i++) {
        jv *row = rows->items[i];
        jv *files = jv_get(row, "files");
        const char *id = jv_str(jv_get(row, "id"), "");
        if (!*id || !files || files->type != J_ARR || files->n == 0) continue;
        if (!rec_listed(row) || !rec_text(row)) continue;
        jv *f0 = files->items[0];
        const char *repo = jv_str(jv_get(f0, "repo"), ""), *name = jv_str(jv_get(f0, "name"), "");
        size_t nl = strlen(name);
        if (!*repo || nl < 6 || strchr(name, '/') || strcmp(name + nl - 5, ".gguf")) continue;
        uint64_t total = 0;
        bool ok = true;
        for (int k = 0; k < files->n; k++) {
            double b = jv_num(jv_get(files->items[k], "bytes"), -1);
            if (!fp_isfinite(b) || b <= 0 || b > 9007199254740991.0 ||
                (uint64_t)b > UINT64_MAX - total) { ok = false; break; }
            total += (uint64_t)b;
        }
        if (!ok || total > ram) continue;
        n_cand++;
        double rb = jv_num(jv_get(f0, "resident_bytes"), 0);
        uint64_t resident = fp_isfinite(rb) && rb > 0 && rb < (double)total && (uint64_t)rb < total
                          ? (uint64_t)rb : total;
        if (resident > bar) continue;
        jv *env = jv_get(row, "envelope");
        e[n_fit++] = (rec_entry){ id, repo, name, jv_str(jv_get(env, "fp32_reference"), ""),
                                  jv_str(jv_get(env, "anchor"), ""), total, resident, files->n };
    }
    qsort(e, (size_t)n_fit, sizeof *e, rec_cmp);
    double gib = (double)(1ull << 30);
    printf("recommend: %d listed file%s %s no larger than %.2f GiB, %s; %d keep%s their "
           "resident weights within %.2f GiB, %g of %.2f GiB. Largest first:\n",
           n_cand, n_cand == 1 ? "" : "s", n_cand == 1 ? "is" : "are", (double)ram / gib,
           memory_gib > 0 ? "the --memory figure" : "this machine's RAM",
           n_fit, n_fit == 1 ? "s" : "", (double)bar / gib, share, (double)ram / gib);
    for (int i = 0; i < n_fit; i++) {
        const rec_entry *r = &e[i];
        char size[64] = "";
        if (r->resident < r->total)
            snprintf(size, sizeof size, "  hot set (%.2f GiB file)", (double)r->total / gib);
        else if (r->parts > 1)
            snprintf(size, sizeof size, "  in %d parts", r->parts);
        int stem = (int)strlen(r->name) - 5;
        printf("  %.2f GiB  %s%s  -hf %s:%.*s\n", (double)r->resident / gib, r->id, size,
               r->repo, stem, r->name);
        char first[300];
        rec_sentence(r->anchor, first, sizeof first);
        if (!strcmp(r->ref, "measured"))
            printf("      measured: %s\n", first);
        else if (!strcmp(r->ref, "self"))
            printf("      the publisher is this project, its BF16 file the reference: %s\n", first);
        else
            printf("      unmeasured: %s\n",
                   !strcmp(r->ref, "owed") ? "a publisher float32 comparison is feasible and owed"
                   : !strcmp(r->ref, "infeasible") ? "no publisher float32 reference is feasible"
                   : "no float32 comparison recorded");
        printf("      docs/model-support.md#%s\n", r->id);
    }
    if (n_fit)
        printf("Run one with: runner -hf REPO:STEM -p \"...\"; runner --fit FILE -c N says "
               "which context fits.\n");
    free(e);
    jv_free(doc);
    return 0;
}


// --caps: what this build and machine can do, as one JSON document, with no
// model loaded. Every field comes from the build or a live query, never from
// a flag, which is why it takes no options.
static int run_caps(void) {
    char gname[128];
    bool has_gpu = gpu_available(gname, sizeof(gname));
    // One reading for every number below, so the effective, host and limit
    // figures describe the same moment
    plat_capacity cap;
    plat_capacity_get(&cap);
    printf("{\"version\":\"%s\",\"math\":\"" RUNNER_BUILD_MATH "\",\"os\":\"%s\",\"arch\":\"%s\",\"cpu_cores\":%d,"
           "\"ram_bytes\":%llu,\"ram_available_bytes\":%llu,",
           RUNNER_VERSION,
#if defined(_WIN32)
           "windows",
#elif defined(__APPLE__)
           "macos",
#else
           "linux",
#endif
           RUNNER_BUILD_ARCH,
           cap.cpu_cores, (unsigned long long)cap.ram_bytes,
           // Not total RAM: "model file size <= RAM" is the test that
           // passes right before a machine starts thrashing. A launcher
           // needs to know what is actually free plus reclaimable, so it
           // can refuse a model that will not stay resident.
           (unsigned long long)cap.ram_available_bytes);
    // The three numbers above are what this process may use: inside a
    // container, the host's narrowed by its cgroup limits. A reader that
    // wants the machine, or why the two differ, reads these.
    printf("\"host\":{\"cpu_cores\":%d,\"ram_bytes\":%llu,\"ram_available_bytes\":%llu},"
           "\"limits\":{\"source\":\"%s\",\"cpu_quota\":",
           cap.host_cpu_cores, (unsigned long long)cap.host_ram_bytes,
           (unsigned long long)cap.host_ram_available_bytes, cap.limits_source);
    if (cap.cpu_quota) printf("%d", cap.cpu_quota);
    else printf("null");
    printf(",\"memory_max_bytes\":");
    if (cap.memory_max_bytes) printf("%llu", (unsigned long long)cap.memory_max_bytes);
    else printf("null");
    // The process code page on Windows, and whether the executable asked for
    // UTF-8 (src/runner.manifest): 65001 and true is the shipped state on
    // Windows 10 1903 and later. Anything else means text from the command
    // line and the environment arrives in a legacy code page unless
    // compat.c's own wide reads cover it. null elsewhere: bytes pass through.
    printf("},\"code_page\":");
#ifdef _WIN32
    printf("{\"ansi\":%u,\"utf8_manifest\":%s}", plat_code_page(),
           plat_utf8_manifest() ? "true" : "false");
#else
    printf("null");
#endif
    printf(",\"gpu\":");
    if (has_gpu) {
        size_t vfree = 0, vtotal = 0;
        bool vm = gpu_mem_info(&vfree, &vtotal);
#ifdef __APPLE__
        printf("{\"backend\":\"metal\",\"name\":\"%s\",\"unified_memory\":true",
               gname);
#else
        // queried, not assumed: an integrated CUDA device (DGX Spark's
        // GB10) shares one pool with the CPU, and the first field a
        // launcher reads to decide whether RAM and VRAM are two budgets
        // must not be a compile-time constant that says they are
        printf("{\"backend\":\"cuda\",\"name\":\"%s\",\"unified_memory\":%s",
               gname, gpu_unified_memory() ? "true" : "false");
        printf(",\"min_compute_capability\":\"%s\",\"min_gpu\":\"%s\","
               "\"ptx_target\":\"%s\"",
               RUNNER_CUDA_MIN_CC, RUNNER_CUDA_MIN_GPU,
               RUNNER_CUDA_PTX_TARGET);
        const char *cc = gpu_compute_capability();
        if (cc) printf(",\"compute_capability\":\"%s\"", cc);
#endif
        if (vm)
            printf(",\"vram_bytes\":%llu,\"vram_free_bytes\":%llu",
                   (unsigned long long)vtotal, (unsigned long long)vfree);
        // Read this alongside gpu_quants. "This backend has a sparse-MoE
        // path" and "this exact MoE variant's router/layout/activation is
        // implemented" are different claims; gpu_init() still guards the
        // latter at load.
        printf(",\"moe\":%s", gpu_moe_ok() ? "true" : "false");
        printf(",\"eseries\":%s", gpu_eseries_ok() ? "true" : "false");
        printf(",\"kv_q8\":%s", gpu_kv_q8_ok() ? "true" : "false");
        printf(",\"kv_fp4\":%s", gpu_kv_fp4_ok() ? "true" : "false");
        printf(",\"kv_f32\":%s", gpu_kv_f32_ok() ? "true" : "false");
        // Metal only: a single allocation above this fails even when the
        // file fits in RAM, so ram_available_bytes alone overstates what
        // the GPU path can load. Same argument as moe/kv_q8: don't let a
        // scheduler read capability across a capacity cliff.
        // Proves the binary carries the kernels currently in the tree.
        // make test-shader-embed compares this to a fresh hash of
        // src/kernels.metal.
        const char *ssha = gpu_shader_source_sha();
        if (ssha) printf(",\"shader_source_sha256\":\"%s\"", ssha);
        size_t mws = 0;
        if (gpu_max_working_set(&mws))
            printf(",\"max_working_set_bytes\":%llu",
                   (unsigned long long)mws);
        printf("}");
    } else
        printf("null");
    // the preset table is a property of the build, not of any one model,
    // so --caps can publish it without loading weights
    printf(",\"sampling_presets\":[");
    for (int i = 0; ; i++) {
        const sampler_preset *sp = sampler_preset_at(i);
        if (!sp) break;
        char esc_src[512];
        json_escape(sp->source, strlen(sp->source), esc_src, sizeof(esc_src));
        printf("%s{\"name\":\"%s\",\"temperature\":%.2f,\"top_p\":%.2f,"
               "\"top_k\":%d,\"min_p\":%.2f,\"repeat_penalty\":%.2f,"
               "\"source\":\"%s\"}",
               i ? "," : "", sp->name, (double)sp->temp, (double)sp->top_p,
               sp->top_k, (double)sp->min_p, (double)sp->repeat_penalty,
               esc_src);
    }
    printf("]");
    // KV cache formats this build can store. Both are available on every
    // backend (CPU and CUDA); q8 needs head_dim % 32 == 0, which is a
    // per-model property and so is reported at load, not here. f16 is the
    // default because q8 is lossy — it does not reproduce f16 output.
    printf(",\"kv_types\":[\"f16\",\"q8\",\"k8v4\",\"fp4\"],\"kv_type_default\":\"f16\"");
    // Placement modes controllers may safely request. cpu_moe means the
    // CUDA backend can keep dense/attention tensors resident while sparse
    // expert FFNs execute from system RAM.
    // cpu_moe_partial advertises the optional layer count / auto fit, so a
    // controller can size the expert split instead of guessing all-or-none.
    printf(",\"tensor_placement\":{\"cpu_moe\":true,"
           "\"cpu_moe_partial\":true}");
    // the fixed -m swap-registry capacity, so a controller bounds the set of
    // models it launches instead of overflowing it (see RUNNER_MAX_MODELS)
    printf(",\"max_models\":%d", RUNNER_MAX_MODELS);
    // One table, two consumers: `quants` is every format the engine reads, and
    // `gpu_quants` the same table filtered by the backend's own admission
    // (gpu_quant_ok -> gpu_type_ok), so --caps cannot advertise a kernel that
    // does not exist; a new format needs one edit, in the backend.
    static const struct { const char *name; int type; } QUANTS[] = {
        { "F32",    T_F32    }, { "F16",    T_F16    },
        { "BF16",   T_BF16   }, { "Q8_0",   T_Q8_0   },
        { "Q4_0",   T_Q4_0   }, { "Q4_1",   T_Q4_1   },
        { "Q5_0",   T_Q5_0   }, { "Q5_1",   T_Q5_1   },
        { "Q2_K",   T_Q2_K   }, { "Q3_K",   T_Q3_K   },
        { "Q4_K",   T_Q4_K   }, { "Q5_K",   T_Q5_K   },
        { "Q6_K",   T_Q6_K   }, { "IQ4_NL", T_IQ4_NL },
        { "IQ4_XS", T_IQ4_XS }, { "MXFP4",  T_MXFP4  },
        { "IQ1_S",  T_IQ1_S  }, { "IQ1_M",  T_IQ1_M  },
        { "IQ2_XXS", T_IQ2_XXS }, { "IQ2_XS", T_IQ2_XS },
        { "IQ2_S",  T_IQ2_S  },
        { "IQ3_XXS", T_IQ3_XXS }, { "IQ3_S", T_IQ3_S },
        { "NVFP4",  T_NVFP4  },
    };
    const size_t n_quants = sizeof QUANTS / sizeof *QUANTS;
    printf(",\"quants\":[");
    for (size_t qi = 0; qi < n_quants; qi++)
        printf("%s\"%s\"", qi ? "," : "", QUANTS[qi].name);
    // gpu_init() still refuses unsupported architectures and layouts; this
    // is the tensor-format half only, which is what an advisor filters on.
    printf("],\"gpu_quants\":[");
    for (size_t qi = 0, shown_q = 0; qi < n_quants; qi++)
        if (gpu_quant_ok(QUANTS[qi].type))
            printf("%s\"%s\"", shown_q++ ? "," : "", QUANTS[qi].name);
    printf("]");
    // the architectures model_load will admit, so a catalog/advisor can
    // filter unrunnable models by arch without shipping its own copy of the
    // allowlist (single source of truth: the admitted rows of arch.h)
    printf(",\"architectures\":[");
    size_t n_arch;
    const arch_desc *arches = arch_rows(&n_arch);
    for (size_t i = 0, shown = 0; i < n_arch; i++)
        if (!arches[i].refused && !arches[i].pending) printf("%s\"%s\"", shown++ ? "," : "", arches[i].name);
    // the ones that load before their admission: a real file of each is not yet validated (arch.h's pending)
    printf("],\"architectures_pending\":[");
    for (size_t i = 0, shown = 0; i < n_arch; i++)
        if (!arches[i].refused && arches[i].pending) {
            char esc_why[512];   // the reason as a JSON string, as the presets' sources above
            json_escape(arches[i].pending, strlen(arches[i].pending), esc_why, sizeof esc_why);
            printf("%s{\"name\":\"%s\",\"why\":\"%s\"}", shown++ ? "," : "", arches[i].name, esc_why);
        }
    printf("]}\n");
    return 0;
}

// Everything the command line sets, each with its default, before any
// resource exists. Preparation further down overwrites some of it the way a
// flag would (--resume and --verify take their settings from the image or the
// record); the model, tokenizer, engine and loaded records live in main().
typedef struct {
    // what to run on, and the prompt
    const char *model_path, *hf_spec, *prompt, *prompt_file, *system_prompt;
    const char *tmpl_arg, *schema_file;
    int n_predict, n_threads, reserve_cpu_pct, thinking;
    bool n_given, kv_given, seed_given;
    bool interactive, verbose, no_bos, ignore_eos, json_mode;
    // modes that answer without generating
    bool serve, caps, tool_info, bench_json, score;
    // --pull: fetch to the cache and exit. pull_other is the first option
    // given beside it other than --json, which the mode refuses by name
    const char *pull_spec, *pull_other;
    int  score_top;   // --score-top: each scored position's N most likely tokens
    const char *score_out;   // --score-out: the score JSON to this file, not stdout
    int  score_tokens;       // --score-tokens: score the text's first N tokens only
    const char *score_ref;   // --score-ref: pinned ref-logits manifest for streaming f64 KL
    const char *score_ids;   // --score-ids: score these token ids (a JSON array), not a text
    bool adapt_info;    // --adapt-info: adapter eligibility as JSON
    bool doctor;        // --doctor: one diagnostic report, then exit
    bool doctor_text;   // --doctor-include-text: keep the probe's text
    const char *decide_path;   // --decide FILE (jsonl of /v1/decide requests)
    const char *systemone_path; // --systemone FILE (jsonl of /v1/systemone requests)
    const char *fit_path;
    // The merged spellings (--record, --rewrite, --info fit, the serve
    // defaults), resolved onto the fields above once the whole line is
    // parsed, in cli_resolve_shape(); the fields the modes read stay the
    // ones they always read.
    bool fit_info;                 // --info fit: fit-check -m without loading it
    // --format text|json for --info fit / --fit (R10.32); fit_json is its
    // resolved value, and fit_no_model a JSON fit asked without -m, which
    // answers with the refusal object instead of a CLI error
    const char *fit_format;
    bool fit_json, fit_no_model;
    // --info recommend (runner recommend, R10.25): its roster, the RAM to plan
    // for (0 = this machine's) and the share of it the resident weights may take
    bool recommend, cached, sizes_only;
    const char *cached_other;
    const char *roster_path;
    double memory_gib, ram_share;
    const char *record_path;       // --record PATH: receipts dir under --serve, else transcript
    const char *rewrite_out;       // --rewrite OUT: the one tensor-rewrite verb
    const char *quant_error_out;   // R4.7.3: --quant-error OUT.jsonl, per-tensor type costs
    bool rewrite_merge, rewrite_context;   // its --merge-lora / --context-surgery triggers
    bool vram_wait_given, yield_given, port_given, ttl_given;
    // serving
    int port, parallel, ttl;
    long parent_pid;
    bool force_uncertified;
    bool bare;   // nothing asked of this run: no arguments at all
    // R1.2.2: per-request receipts in serve mode
    const char *receipts_dir;
    int receipts_keep;
    const char *kv_snapshots;
    const char *kv_snapshots_auto;
    const char *sessions_path;   // --sessions DIR (R1.3.5)
    // R8.6: --adapter NAME=PATH, repeatable; served per request as "<model>:NAME"
    const char *adapter_names[16], *adapter_paths[16];
    int n_adapters;
    // speculation and reasoning controls
    const char *draft_path;
    bool draft_required, mtp_on, draft_lookup, loop_guard;
    // A replay preserves the receipt's default-source marker for either draft.
    bool draft_off, mtp_default, lookup_default;
    int draft_k;
    // R4.12.16: server-side default reasoning budget in tokens (0 = off); a
    // request's reasoning_max_tokens overrides it either way.
    int reasoning_budget;
    const char *reasoning_budget_message;   // NULL = the built-in line
    float reasoning_temp;                    // < 0 = off
    // loop_guard: R4.12.18, off by default
    // file transformations
    const char *quant_out, *quant_type, *prune_experts, *remove_sublayer;
    const char *type_plan, *merge_out, *context_out;
    const char *imatrix;    // calibration for the importance-weighted writers
    bool type_plan_strict, merge_allow_erased;
    bool type_plan_show;       // R4.55: list the plan's decision per tensor, write nothing
    // adapters and training
    const char *lora_path;
    const char *lora_sig;   // R1.2.3: the adapter's OMS bundle
    float lora_scale;
    const char *lora_paths[MODEL_MAX_LORAS];
    float lora_scales[MODEL_MAX_LORAS];
    float raw_lora_scales[MODEL_MAX_LORAS];
    int n_loras, n_lora_scales;
    const char *train_path, *train_out, *dpo_path, *train_lp_path, *train_teacher;
    int train_steps, train_ctx, lora_rank, save_every;
    bool train_eot;
    float train_lr, dpo_beta;
    // R8.17, the distillation recipe: the lr schedule, rows per step, the
    // decay, resuming a checkpoint, held-out evals, the kill rule and the
    // stop file
    int lr_schedule, lr_warmup, train_batch, eval_every, kill_at, n_eval;
    float lr_floor, weight_decay, kill_min_rel;
    const char *train_resume, *stop_file, *kill_metric;
    const char *eval_spec[8];
    const char *recipe_flag;   // the first R8.17 flag given, for refusals
    bool train_gpu;            // --train-gpu: CUDA or Metal products
    bool gpu_requested;        // explicit --gpu auto or positive layer count
    bool train_full;           // R8.25.2 --train-full: every dense projection, no adapter
    bool train_kv_f32;         // R8.25.2 --train-kv-f32: an f32 KV cache for a training run
    bool kv_f32_cli;           // R6.32 --kv f32: the same cache for any run, CPU only
    uint64_t train_gpu_budget; // --train-gpu-budget BYTES (0: the free memory)
    // records, signing, verification, watermarks, session images
    const char *transcript_path, *transcript_prev, *sign_key, *keygen_path;
    const char *keygen_algo, *lineage_path, *require_eval;
    const char *sign_record, *record_prev, *check_record;
    const char *replay_train, *replay_data;
    bool replay_has_images_sha;
    char replay_want_images_sha[65];
    const char *replay_segment;   // attest replay --segment A..B (R17.9 step 4)
    int replay_sample;            // attest replay --sample s (step 4b)
    bool sample_given;
    const char *audit_seed, *audit_report;   // its --seed S and --report FILE
    int replay_stop_at;           // a segment replay stops after this step
    // R17.9(c): --unlearn PARENT --drop D (a retrain without D's rows), and
    // attest unlearn RECORD --parent-data DATA1 --dropped D (its audit)
    const char *unlearn_parent, *unlearn_drop, *unlearn_audit, *unlearn_parent_data, *unlearn_dropped;
    const char *unlearn_retained;   // the retained rows' file, written beside the output
    int unlearn_count, unlearn_distinct;
    bool allow_same_binary, train_out_given;
    int replay_resumed_at;
    // R1.2.1: receipt bundles
    const char *export_bundle, *bundle_out, *check_bundle;
    const char *export_pack, *pack_out, *check_pack, *pack_envelope;
    const char *pack_attach[PACK_MAX_ATTACH];
    int n_pack_attach;
    const char *mmproj_path;
    char *mmproj_auto_owned;
    bool no_mmproj;
    const char *vision_lora_mode;
    const char *image_paths[16];
    int n_images;
    const char *trust_key, *model_sig, *model_pubkey, *sign_model, *model_key;
    bool require_signed, require_signed_model;
    const char *watermark_path, *watermark_keygen, *detect_path;
    const char *verify_path, *session_out, *resume_path;
    int suspend_after;
    bool fork_seed_given;
    uint64_t fork_seed;
    // -s as given. smp.rng holds the sampler state it mixes to
    // (sampler_seed_state); the adapter initialisation and the training
    // record read the seed itself, as they always have.
    uint64_t seed;
    model_params mp;
    // The four sampling knobs are filled in from the model's family preset
    // once the model is known; anything named on the command line is recorded
    // in ov and wins over the preset. smp holds the seed until then.
    sampler smp;
    sampler_override ov;
} cli_opts;

// What --verify read from its record before the load: the parsed record,
// its signature state and public key, and the chain link it names. The
// replay after the load reads all four.
typedef struct {
    jv *rec;
    receipt_sig_state rsig;   // the record's signature state
    char rec_pub[SIGN_PUBHEX_CAP];
    char prev[65];
    int route;                // the CUDA arithmetic routes it pins (gpu.h GR_*)
    // R3.72: a tiled turn's decode schedule, read before the load; NULL otherwise
    micro_sched *micro;
} cli_verify;

// What a mode runs on once the model is loaded: the model and its tokenizer,
// the engine over them and the prompt token buffer, which cli_cleanup frees
// together, and the facts the load decided that records and reports name.
typedef struct {
    model_t m;
    tokenizer tok;
    engine e;
    int32_t *toks;
    size_t tok_cap;
    char model_sig_json[OMS_RESULT_JSON_CAP];     // load-time OMS verdict for the receipt
    char adapter_sig_json[OMS_RESULT_JSON_CAP];   // and the adapter's (R1.2.3)
    // the measured-envelope verdict the one-shot model loaded under, for its
    // transcript (R1.1.5); unknown on paths that never ran the gate
    int env_state;
    bool env_known;
    char sampling[256];           // the effective sampler, as the load line says
    double load_s;
    char prev_hash[65];           // --transcript-prev's chain hash, read before the load
    // R17.9 step 4: the numbered checkpoints this run wrote, for the record's
    // checkpoints and checkpoint_chain (train_checkpoint fills it)
    struct train_ckpt { int step; long long cursor; char adapter[65], optim[65]; } *ckpt;
    int n_ckpt, cap_ckpt;
    // R19.17.1: a split set's name, its first part's path, whichever part was loaded (set_parts > 1); the surfaces
    // that name THE MODEL name it by this (cli_model_name), the ones that name a file beside its digest keep the file
    char set_path[4096];
    uint32_t set_parts;
} cli_run;

// the path the loaded model goes by: a split set's first part, or the path itself
static const char *cli_model_name(const cli_run *rt, const char *path) {
    return rt && rt->set_parts > 1 ? rt->set_path : path;
}

static void cli_opts_init(cli_opts *o) {
    memset(o, 0, sizeof *o);
    o->keygen_algo = SIGN_ALGO_ED25519;
    o->n_predict = 256;
    o->port = 8080;
    o->parallel = 1;
    o->ttl = -1;   // -1: 300 for swap mode, never for single
    o->draft_k = 0;   // the engine's default per backend and source
    o->reasoning_temp = -1.0f;
    o->thinking = THINK_DEFAULT;
    o->lora_scale = 1.0f;
    o->train_out = "adapter-out.gguf";
    o->train_steps = 100;
    o->train_ctx = 128;
    o->lora_rank = 8;
    o->train_lr = 1e-4f;   // TRAIN_LR_DEFAULT (train_risk_warn)
    o->dpo_beta = 0.1f;
    o->lr_floor = 0.1f;
    o->weight_decay = 0.01f;   // TRAIN_ADAM_WD, the decay before R8.17
    // RUNNER_VRAM_PRIORITY sets the baseline; --vram-priority (parsed below)
    // overrides it, same precedence as every other env/flag pair in runner.
    o->mp.vram_priority = (int)env_i64("RUNNER_VRAM_PRIORITY", -1000, 1000, 0);
}


// The flags, in order. Parsing stops where an early exit stands (--version,
// --help), so a flag after one is never read; *rc is the process exit
// status whenever this returns false.
// R8.17: notes the first recipe flag (--lr-schedule, --train-batch, ...) so a
// run without --train can refuse it by name; true, so it reads as a condition.
static bool recipe_flag(cli_opts *o, const char *flag) {
    if (!o->recipe_flag) o->recipe_flag = flag;
    return true;
}

// An optional operand: the next token when there is one and it is not a
// flag (every flag starts with '-', and no optional operand is negative).
// Consumes it. The caller decides what a NULL means.
static const char *opt_operand(int argc, char **argv, int *i) {
    if (*i + 1 < argc && argv[*i + 1][0] != '-') return argv[++*i];
    return NULL;
}

// The regular options: a string, a flag, or a number in a range, stored at
// one field of cli_opts (and, for some, a "given" flag beside it). One row
// each. They were 130 arms of cli_parse's if-chain; what is left in the chain
// is the options that do more than store a value. OPT_AT fails the build
// when a row names a field of another type than its kind stores.
typedef enum { OPT_STR, OPT_FLAG, OPT_INT, OPT_TOK, OPT_FLOAT, OPT_U64 } cli_opt_kind;
typedef struct {
    const char *name, *alias;   // the flag and, for a few, a second spelling
    cli_opt_kind kind;
    bool recipe;                // an R8.17 recipe flag (recipe_flag)
    size_t at, given;           // offsets into cli_opts; given is OPT_NONE or a bool set alongside
    double lo, hi;              // the accepted range of an OPT_INT or OPT_FLOAT
} cli_opt;
#define OPT_NONE ((size_t)-1)
#define OPT_AT(type, field) \
    (offsetof(cli_opts, field) + 0 * sizeof(char[_Generic(((cli_opts *)0)->field, type: 1)]))
static const cli_opt CLI_OPTS[] = {
    { "-m", NULL, OPT_STR, false, OPT_AT(const char *, model_path), OPT_NONE, 0, 0 },
    { "--pull", NULL, OPT_STR, false, OPT_AT(const char *, pull_spec), OPT_NONE, 0, 0 },
    { "--sizes-only", NULL, OPT_FLAG, false, OPT_AT(bool, sizes_only), OPT_NONE, 0, 0 },
    { "-hf", "--hf", OPT_STR, false, OPT_AT(const char *, hf_spec), OPT_NONE, 0, 0 },
    { "-p", NULL, OPT_STR, false, OPT_AT(const char *, prompt), OPT_NONE, 0, 0 },
    { "-f", NULL, OPT_STR, false, OPT_AT(const char *, prompt_file), OPT_NONE, 0, 0 },
    { "-n", NULL, OPT_INT, false, OPT_AT(int, n_predict), OPT_AT(bool, n_given), -1, INT_MAX },
    { "-c", "--context", OPT_TOK, false, OPT_AT(int, mp.n_ctx), OPT_NONE, 0, INT_MAX },
    { "--ctx", NULL, OPT_TOK, false, OPT_AT(int, mp.n_ctx), OPT_NONE, 0, INT_MAX },
    { "-b", NULL, OPT_TOK, false, OPT_AT(int, mp.n_batch), OPT_NONE, 0, INT_MAX },
    { "-t", NULL, OPT_INT, false, OPT_AT(int, n_threads), OPT_NONE, 0, INT_MAX },
    { "-s", NULL, OPT_U64, false, OPT_AT(uint64_t, smp.rng), OPT_AT(bool, seed_given), 0, 0 },
    { "-i", NULL, OPT_FLAG, false, OPT_AT(bool, interactive), OPT_NONE, 0, 0 },
    { "-v", NULL, OPT_FLAG, false, OPT_AT(bool, verbose), OPT_NONE, 0, 0 },
    { "--serve", NULL, OPT_FLAG, false, OPT_AT(bool, serve), OPT_NONE, 0, 0 },
    { "--force-uncertified", NULL, OPT_FLAG, false, OPT_AT(bool, force_uncertified), OPT_NONE, 0, 0 },
    { "--port", NULL, OPT_INT, false, OPT_AT(int, port), OPT_AT(bool, port_given), 1, 65535 },
    { "--parallel", NULL, OPT_INT, false, OPT_AT(int, parallel), OPT_NONE, 1, 16 },
    { "--ttl", NULL, OPT_INT, false, OPT_AT(int, ttl), OPT_AT(bool, ttl_given), -1, INT_MAX },
    { "--json-schema", NULL, OPT_STR, false, OPT_AT(const char *, schema_file), OPT_NONE, 0, 0 },
    // The one rewrite verb and its two triggers. The older verbs took
    // the output themselves: a trigger followed by a non-flag token is
    // that older form.
    { "--rewrite", NULL, OPT_STR, false, OPT_AT(const char *, rewrite_out), OPT_NONE, 0, 0 },
    { "--quant-error", NULL, OPT_STR, false, OPT_AT(const char *, quant_error_out), OPT_NONE, 0, 0 },
    { "--quantize", NULL, OPT_STR, false, OPT_AT(const char *, quant_out), OPT_NONE, 0, 0 },
    { "--merge-allow-erased", NULL, OPT_FLAG, false, OPT_AT(bool, merge_allow_erased), OPT_NONE, 0, 0 },
    // --record PATH is the transcript file of a one-shot run or the
    // receipts directory of a server; which one is known once the whole
    // line is parsed (cli_resolve_shape)
    { "--record", NULL, OPT_STR, false, OPT_AT(const char *, record_path), OPT_NONE, 0, 0 },
    { "--transcript", NULL, OPT_STR, false, OPT_AT(const char *, transcript_path), OPT_NONE, 0, 0 },
    { "--verify", NULL, OPT_STR, false, OPT_AT(const char *, verify_path), OPT_NONE, 0, 0 },
    { "--sign-key", NULL, OPT_STR, false, OPT_AT(const char *, sign_key), OPT_NONE, 0, 0 },
    { "--lineage", NULL, OPT_STR, false, OPT_AT(const char *, lineage_path), OPT_NONE, 0, 0 },
    { "--require-eval", NULL, OPT_STR, false, OPT_AT(const char *, require_eval), OPT_NONE, 0, 0 },
    { "--keygen", NULL, OPT_STR, false, OPT_AT(const char *, keygen_path), OPT_NONE, 0, 0 },
    { "--sign-record", NULL, OPT_STR, false, OPT_AT(const char *, sign_record), OPT_NONE, 0, 0 },
    { "--check-record", NULL, OPT_STR, false, OPT_AT(const char *, check_record), OPT_NONE, 0, 0 },
    { "--replay-train", NULL, OPT_STR, false, OPT_AT(const char *, replay_train), OPT_NONE, 0, 0 },
    { "--segment", NULL, OPT_STR, false, OPT_AT(const char *, replay_segment), OPT_NONE, 0, 0 },
    { "--sample", NULL, OPT_INT, false, OPT_AT(int, replay_sample), OPT_AT(bool, sample_given), 0, INT_MAX },
    { "--seed", NULL, OPT_STR, false, OPT_AT(const char *, audit_seed), OPT_NONE, 0, 0 },
    { "--report", NULL, OPT_STR, false, OPT_AT(const char *, audit_report), OPT_NONE, 0, 0 },
    { "--replay-data", NULL, OPT_STR, false, OPT_AT(const char *, replay_data), OPT_NONE, 0, 0 },
    { "--unlearn", NULL, OPT_STR, false, OPT_AT(const char *, unlearn_parent), OPT_NONE, 0, 0 },
    { "--drop", NULL, OPT_STR, false, OPT_AT(const char *, unlearn_drop), OPT_NONE, 0, 0 },
    { "--unlearn-audit", NULL, OPT_STR, false, OPT_AT(const char *, unlearn_audit), OPT_NONE, 0, 0 },
    { "--parent-data", NULL, OPT_STR, false, OPT_AT(const char *, unlearn_parent_data), OPT_NONE, 0, 0 },
    { "--dropped", NULL, OPT_STR, false, OPT_AT(const char *, unlearn_dropped), OPT_NONE, 0, 0 },
    { "--allow-same-binary", NULL, OPT_FLAG, false, OPT_AT(bool, allow_same_binary), OPT_NONE, 0, 0 },
    { "--export-bundle", NULL, OPT_STR, false, OPT_AT(const char *, export_bundle), OPT_NONE, 0, 0 },
    { "--bundle-out", NULL, OPT_STR, false, OPT_AT(const char *, bundle_out), OPT_NONE, 0, 0 },
    { "--check-bundle", NULL, OPT_STR, false, OPT_AT(const char *, check_bundle), OPT_NONE, 0, 0 },
    { "--export-pack", NULL, OPT_STR, false, OPT_AT(const char *, export_pack), OPT_NONE, 0, 0 },
    { "--pack-out", NULL, OPT_STR, false, OPT_AT(const char *, pack_out), OPT_NONE, 0, 0 },
    { "--pack-envelope", NULL, OPT_STR, false, OPT_AT(const char *, pack_envelope), OPT_NONE, 0, 0 },
    { "--check-pack", NULL, OPT_STR, false, OPT_AT(const char *, check_pack), OPT_NONE, 0, 0 },
    { "--receipts", NULL, OPT_STR, false, OPT_AT(const char *, receipts_dir), OPT_NONE, 0, 0 },
    { "--record-keep", "--receipts-keep", OPT_INT, false, OPT_AT(int, receipts_keep), OPT_NONE, 0, 100000000 },
    { "--keygen-algo", NULL, OPT_STR, false, OPT_AT(const char *, keygen_algo), OPT_NONE, 0, 0 },
    { "--require-signed", NULL, OPT_FLAG, false, OPT_AT(bool, require_signed), OPT_NONE, 0, 0 },
    { "--trust-key", NULL, OPT_STR, false, OPT_AT(const char *, trust_key), OPT_NONE, 0, 0 },
    { "--model-sig", NULL, OPT_STR, false, OPT_AT(const char *, model_sig), OPT_NONE, 0, 0 },
    { "--model-pubkey", NULL, OPT_STR, false, OPT_AT(const char *, model_pubkey), OPT_NONE, 0, 0 },
    { "--sign-model", NULL, OPT_STR, false, OPT_AT(const char *, sign_model), OPT_NONE, 0, 0 },
    { "--model-key", NULL, OPT_STR, false, OPT_AT(const char *, model_key), OPT_NONE, 0, 0 },
    { "--watermark", NULL, OPT_STR, false, OPT_AT(const char *, watermark_path), OPT_NONE, 0, 0 },
    { "--watermark-keygen", NULL, OPT_STR, false, OPT_AT(const char *, watermark_keygen), OPT_NONE, 0, 0 },
    { "--detect-watermark", NULL, OPT_STR, false, OPT_AT(const char *, detect_path), OPT_NONE, 0, 0 },
    { "--kv-snapshots", NULL, OPT_STR, false, OPT_AT(const char *, kv_snapshots), OPT_NONE, 0, 0 },
    { "--kv-snapshots-auto", NULL, OPT_STR, false, OPT_AT(const char *, kv_snapshots_auto), OPT_NONE, 0, 0 },
    { "--sessions", NULL, OPT_STR, false, OPT_AT(const char *, sessions_path), OPT_NONE, 0, 0 },
    { "--session-out", NULL, OPT_STR, false, OPT_AT(const char *, session_out), OPT_NONE, 0, 0 },
    { "--resume", NULL, OPT_STR, false, OPT_AT(const char *, resume_path), OPT_NONE, 0, 0 },
    { "--suspend-after", NULL, OPT_INT, false, OPT_AT(int, suspend_after), OPT_NONE, 1, INT_MAX },
    { "--fork-seed", NULL, OPT_U64, false, OPT_AT(uint64_t, fork_seed), OPT_AT(bool, fork_seed_given), 0, 0 },
    { "--require-signed-model", NULL, OPT_FLAG, false, OPT_AT(bool, require_signed_model), OPT_NONE, 0, 0 },
    { "--quant", NULL, OPT_STR, false, OPT_AT(const char *, quant_type), OPT_NONE, 0, 0 },
    { "--prune-experts", NULL, OPT_STR, false, OPT_AT(const char *, prune_experts), OPT_NONE, 0, 0 },
    { "--remove-sublayer", NULL, OPT_STR, false, OPT_AT(const char *, remove_sublayer), OPT_NONE, 0, 0 },
    { "--type-plan", NULL, OPT_STR, false, OPT_AT(const char *, type_plan), OPT_NONE, 0, 0 },
    { "--type-plan-strict", NULL, OPT_FLAG, false, OPT_AT(bool, type_plan_strict), OPT_NONE, 0, 0 },
    { "--type-plan-show", NULL, OPT_FLAG, false, OPT_AT(bool, type_plan_show), OPT_NONE, 0, 0 },
    { "--imatrix", NULL, OPT_STR, false, OPT_AT(const char *, imatrix), OPT_NONE, 0, 0 },
    { "--temp", NULL, OPT_FLOAT, false, OPT_AT(float, ov.temp), OPT_AT(bool, ov.has_temp), 0, FLT_MAX },
    { "--top-k", NULL, OPT_INT, false, OPT_AT(int, ov.top_k), OPT_AT(bool, ov.has_top_k), 0, INT_MAX },
    { "--top-p", NULL, OPT_FLOAT, false, OPT_AT(float, ov.top_p), OPT_AT(bool, ov.has_top_p), 0, 1 },
    { "--min-p", NULL, OPT_FLOAT, false, OPT_AT(float, ov.min_p), OPT_AT(bool, ov.has_min_p), 0, 1 },
    { "--repeat-penalty", NULL, OPT_FLOAT, false, OPT_AT(float, ov.repeat_penalty), OPT_AT(bool, ov.has_repeat_penalty), FLT_MIN, FLT_MAX },
    { "--rope-scale", NULL, OPT_FLOAT, false, OPT_AT(float, mp.rope_scale), OPT_NONE, 0, FLT_MAX },
    { "--yarn-factor", NULL, OPT_FLOAT, false, OPT_AT(float, mp.yarn_factor), OPT_NONE, 1, FLT_MAX },
    { "--rope-base", NULL, OPT_FLOAT, false, OPT_AT(float, mp.rope_base), OPT_NONE, 0, FLT_MAX },
    { "--system", NULL, OPT_STR, false, OPT_AT(const char *, system_prompt), OPT_NONE, 0, 0 },
    { "--chat-template", NULL, OPT_STR, false, OPT_AT(const char *, tmpl_arg), OPT_NONE, 0, 0 },
    { "--no-bos", NULL, OPT_FLAG, false, OPT_AT(bool, no_bos), OPT_NONE, 0, 0 },
    { "--ignore-eos", NULL, OPT_FLAG, false, OPT_AT(bool, ignore_eos), OPT_NONE, 0, 0 },
    { "--mlock", NULL, OPT_FLAG, false, OPT_AT(bool, mp.mlock), OPT_NONE, 0, 0 },
    { "--hot-experts", NULL, OPT_INT, false, OPT_AT(int, mp.hot_experts), OPT_AT(bool, mp.hot_experts_given), 0, NEMOCHONK_MAX_EXPERTS },
    { "--pcie-frac", NULL, OPT_FLOAT, false, OPT_AT(float, mp.pcie_frac), OPT_NONE, 0, 1 },
    { "--mtp-vocab", NULL, OPT_INT, false, OPT_AT(int, mp.mtp_vocab), OPT_NONE, 0, INT_MAX },
    { "--no-mtp", NULL, OPT_FLAG, false, OPT_AT(bool, mp.no_mtp), OPT_NONE, 0, 0 },
    { "--draft-required", NULL, OPT_FLAG, false, OPT_AT(bool, draft_required), OPT_NONE, 0, 0 },
    { "--draft-k", NULL, OPT_INT, false, OPT_AT(int, draft_k), OPT_NONE, 1, 15 },
    { "--draft-conf-min", NULL, OPT_FLOAT, false, OPT_AT(float, mp.draft_conf_min), OPT_NONE, 0, 1 },
    { "--draft-lookup", NULL, OPT_FLAG, false, OPT_AT(bool, draft_lookup), OPT_NONE, 0, 0 },
    { "--reasoning-budget", NULL, OPT_INT, false, OPT_AT(int, reasoning_budget), OPT_NONE, 0, INT_MAX },
    { "--reasoning-budget-message", NULL, OPT_STR, false, OPT_AT(const char *, reasoning_budget_message), OPT_NONE, 0, 0 },
    { "--loop-guard", NULL, OPT_FLAG, false, OPT_AT(bool, loop_guard), OPT_NONE, 0, 0 },
    { "--reasoning-temp", NULL, OPT_FLOAT, false, OPT_AT(float, reasoning_temp), OPT_NONE, 0, 2 },
    { "--bench-json", NULL, OPT_FLAG, false, OPT_AT(bool, bench_json), OPT_NONE, 0, 0 },
    { "--doctor", NULL, OPT_FLAG, false, OPT_AT(bool, doctor), OPT_NONE, 0, 0 },
    { "--score-top", NULL, OPT_INT, false, OPT_AT(int, score_top), OPT_NONE, 1, 256 },
    { "--score-out", NULL, OPT_STR, false, OPT_AT(const char *, score_out), OPT_NONE, 0, 0 },
    { "--score-tokens", NULL, OPT_INT, false, OPT_AT(int, score_tokens), OPT_NONE, 2, INT_MAX },
    { "--score-ref", NULL, OPT_STR, false, OPT_AT(const char *, score_ref), OPT_NONE, 0, 0 },
    { "--score-ids", NULL, OPT_STR, false, OPT_AT(const char *, score_ids), OPT_NONE, 0, 0 },
    { "--decide", NULL, OPT_STR, false, OPT_AT(const char *, decide_path), OPT_NONE, 0, 0 },
    { "--systemone", NULL, OPT_STR, false, OPT_AT(const char *, systemone_path), OPT_NONE, 0, 0 },
    { "--lora-sig", NULL, OPT_STR, false, OPT_AT(const char *, lora_sig), OPT_NONE, 0, 0 },
    { "--train", NULL, OPT_STR, false, OPT_AT(const char *, train_path), OPT_NONE, 0, 0 },
    { "--train-dpo", NULL, OPT_STR, false, OPT_AT(const char *, dpo_path), OPT_NONE, 0, 0 },
    { "--dpo-beta", NULL, OPT_FLOAT, false, OPT_AT(float, dpo_beta), OPT_NONE, 0, FLT_MAX },
    { "--train-eot", NULL, OPT_FLAG, false, OPT_AT(bool, train_eot), OPT_NONE, 0, 0 },
    { "--train-steps", NULL, OPT_INT, false, OPT_AT(int, train_steps), OPT_NONE, 1, INT_MAX },
    { "--train-out", NULL, OPT_STR, false, OPT_AT(const char *, train_out), OPT_AT(bool, train_out_given), 0, 0 },
    { "--train-logprobs", NULL, OPT_STR, false, OPT_AT(const char *, train_lp_path), OPT_NONE, 0, 0 },
    { "--train-teacher", NULL, OPT_STR, false, OPT_AT(const char *, train_teacher), OPT_NONE, 0, 0 },
    { "--train-ctx", NULL, OPT_TOK, false, OPT_AT(int, train_ctx), OPT_NONE, 2, INT_MAX },
    { "--lr", NULL, OPT_FLOAT, false, OPT_AT(float, train_lr), OPT_NONE, 0, 1 },
    { "--lora-rank", NULL, OPT_INT, false, OPT_AT(int, lora_rank), OPT_NONE, 1, 512 },
    { "--save-every", NULL, OPT_INT, false, OPT_AT(int, save_every), OPT_NONE, 0, INT_MAX },
    { "--lr-warmup", NULL, OPT_INT, true, OPT_AT(int, lr_warmup), OPT_NONE, 0, INT_MAX },
    { "--lr-floor", NULL, OPT_FLOAT, true, OPT_AT(float, lr_floor), OPT_NONE, 0, 1 },
    { "--train-batch", NULL, OPT_INT, true, OPT_AT(int, train_batch), OPT_NONE, 1, 65536 },
    { "--weight-decay", NULL, OPT_FLOAT, false, OPT_AT(float, weight_decay), OPT_NONE, 0, 1 },
    { "--train-gpu", NULL, OPT_FLAG, false, OPT_AT(bool, train_gpu), OPT_NONE, 0, 0 },
    { "--train-full", NULL, OPT_FLAG, true, OPT_AT(bool, train_full), OPT_NONE, 0, 0 },
    { "--train-resume", NULL, OPT_STR, true, OPT_AT(const char *, train_resume), OPT_NONE, 0, 0 },
    { "--eval-every", NULL, OPT_INT, true, OPT_AT(int, eval_every), OPT_NONE, 1, INT_MAX },
    { "--stop-file", NULL, OPT_STR, true, OPT_AT(const char *, stop_file), OPT_NONE, 0, 0 },
    { "--kill-at", NULL, OPT_INT, true, OPT_AT(int, kill_at), OPT_NONE, 1, INT_MAX },
    { "--kill-metric", NULL, OPT_STR, true, OPT_AT(const char *, kill_metric), OPT_NONE, 0, 0 },
    { "--kill-min-rel", NULL, OPT_FLOAT, true, OPT_AT(float, kill_min_rel), OPT_NONE, -1, 1 },
    { "--reserve-vram", NULL, OPT_INT, false, OPT_AT(int, mp.reserve_vram_pct), OPT_NONE, 0, 100 },
    { "--reserve-ram", NULL, OPT_INT, false, OPT_AT(int, mp.reserve_ram_pct), OPT_NONE, 0, 100 },
    { "--reserve-cpu", NULL, OPT_INT, false, OPT_AT(int, reserve_cpu_pct), OPT_NONE, 0, 100 },
    { "--vram-priority", NULL, OPT_INT, false, OPT_AT(int, mp.vram_priority), OPT_NONE, -1000, 1000 },
    { "--caps", NULL, OPT_FLAG, false, OPT_AT(bool, caps), OPT_NONE, 0, 0 },
    // Per-MODEL evidence: the native tool-call protocol resolved from this
    // model's chat template (a build property --caps cannot carry). Loads
    // the model, prints one JSON line, exits.
    { "--tool-info", NULL, OPT_FLAG, false, OPT_AT(bool, tool_info), OPT_NONE, 0, 0 },
    { "--adapt-info", NULL, OPT_FLAG, false, OPT_AT(bool, adapt_info), OPT_NONE, 0, 0 },
    { "--fit", NULL, OPT_STR, false, OPT_AT(const char *, fit_path), OPT_NONE, 0, 0 },
    { "--format", NULL, OPT_STR, false, OPT_AT(const char *, fit_format), OPT_NONE, 0, 0 },
    { "--roster", NULL, OPT_STR, false, OPT_AT(const char *, roster_path), OPT_NONE, 0, 0 },
    { "--mmproj", NULL, OPT_STR, false, OPT_AT(const char *, mmproj_path), OPT_NONE, 0, 0 },
    { "--no-mmproj", NULL, OPT_FLAG, false, OPT_AT(bool, no_mmproj), OPT_NONE, 0, 0 },
    { "--vision-lora", NULL, OPT_STR, false, OPT_AT(const char *, vision_lora_mode), OPT_NONE, 0, 0 },
};
#undef OPT_AT

// The value an option needs: the next argument, or the refusal and exit when
// the line ends first.
static const char *cli_next(const char *a, int argc, char **argv, int *i) {
    if (*i + 1 < argc) return argv[++*i];
    fprintf(stderr, "error: %s needs a value\n", a);
    usage_pointer();
    exit(1);
}

// Stores a regular option (CLI_OPTS). True when `a` was one; its value, if
// it takes one, is consumed.
static bool cli_opt_apply(cli_opts *o, const char *a, int argc, char **argv, int *i) {
    for (size_t k = 0; k < sizeof CLI_OPTS / sizeof CLI_OPTS[0]; k++) {
        const cli_opt *c = &CLI_OPTS[k];
        if (strcmp(a, c->name) && !(c->alias && !strcmp(a, c->alias))) continue;
        if (c->recipe) recipe_flag(o, a);
        char *base = (char *)o;
        const char *v = c->kind == OPT_FLAG ? NULL : cli_next(a, argc, argv, i);
        switch (c->kind) {
        case OPT_STR:   *(const char **)(base + c->at) = v; break;
        case OPT_FLAG:  *(bool *)(base + c->at) = true; break;
        case OPT_INT:
            *(int *)(base + c->at) = (int)int_arg(a, v, (long long)c->lo, (long long)c->hi);
            break;
        case OPT_TOK:
            *(int *)(base + c->at) = (int)tok_arg(a, v, (long long)c->lo, (long long)c->hi);
            break;
        case OPT_FLOAT: *(float *)(base + c->at) = (float)float_arg(a, v, c->lo, c->hi); break;
        case OPT_U64:   *(uint64_t *)(base + c->at) = u64_arg(a, v); break;
        }
        if (c->given != OPT_NONE) *(bool *)(base + c->given) = true;
        return true;
    }
    return false;
}

// --reserve P | vram=P,ram=P,cpu=P: one percentage for VRAM and RAM, or
// each budget by name. False with the error printed.
static bool parse_reserve(cli_opts *o, const char *spec) {
    bool all_digits = *spec != 0;
    for (const char *c = spec; *c; c++) all_digits &= (*c >= '0' && *c <= '9');
    if (all_digits) {
        o->mp.reserve_vram_pct = o->mp.reserve_ram_pct =
            (int)int_arg("--reserve", spec, 0, 100);
        return true;
    }
    char buf[256];
    if (strlen(spec) >= sizeof buf) goto bad;
    strcpy(buf, spec);
    for (char *item = buf, *next; item; item = next) {
        next = strchr(item, ',');
        if (next) *next++ = 0;
        char *eq = strchr(item, '=');
        if (!eq || !eq[1]) goto bad;
        *eq = 0;
        int pct = (int)int_arg("--reserve", eq + 1, 0, 100);
        if (!strcmp(item, "vram")) o->mp.reserve_vram_pct = pct;
        else if (!strcmp(item, "ram")) o->mp.reserve_ram_pct = pct;
        else if (!strcmp(item, "cpu")) o->reserve_cpu_pct = pct;
        else goto bad;
    }
    return true;
bad:
    fprintf(stderr, "error: --reserve expects a percentage, or a comma list of "
            "vram=P, ram=P and cpu=P (got %s)\n", spec);
    return false;
}

// --rope linear=F,yarn=F,base=F. False with the error printed.
static bool parse_rope(cli_opts *o, const char *spec) {
    char buf[256];
    if (!*spec || strlen(spec) >= sizeof buf) goto bad;
    strcpy(buf, spec);
    for (char *item = buf, *next; item; item = next) {
        next = strchr(item, ',');
        if (next) *next++ = 0;
        char *eq = strchr(item, '=');
        if (!eq || !eq[1]) goto bad;
        *eq = 0;
        if (!strcmp(item, "linear"))
            o->mp.rope_scale = (float)float_arg("--rope linear", eq + 1, 0, FLT_MAX);
        else if (!strcmp(item, "yarn"))
            o->mp.yarn_factor = (float)float_arg("--rope yarn", eq + 1, 1, FLT_MAX);
        else if (!strcmp(item, "base"))
            o->mp.rope_base = (float)float_arg("--rope base", eq + 1, 0, FLT_MAX);
        else goto bad;
    }
    return true;
bad:
    fprintf(stderr, "error: --rope expects a comma list of linear=F, yarn=F and "
            "base=F (got %s)\n", spec);
    return false;
}

static bool cli_parse(cli_opts *o, int argc, char **argv, int *rc) {
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!o->cached_other && strcmp(a, "--info") && strcmp(a, "--json") && strcmp(a, "--sizes-only")) o->cached_other = a;
        if (!o->pull_other && strcmp(a, "--pull") && strcmp(a, "--json")) o->pull_other = a;
        if (cli_opt_apply(o, a, argc, argv, &i)) continue;
        // gemma-4 renders a non-thinking prompt by default, matching its
        // reference template; --think (on) opts into the thinking shape,
        // off into the non-thinking one, auto leaves it to the template
        if (!strcmp(a, "--think")) {
            const char *v = opt_operand(argc, argv, &i);
            if (!v || !strcmp(v, "on")) o->thinking = THINK_ON;
            else if (!strcmp(v, "off")) o->thinking = THINK_OFF;
            else if (!strcmp(v, "auto")) o->thinking = THINK_DEFAULT;
            else { fprintf(stderr, "error: --think expects on, off or auto\n"); *rc = 1; return false; }
        }
        else if (!strcmp(a, "--no-think")) o->thinking = THINK_OFF;
        // --json alone constrains to one JSON object; --json FILE to the
        // schema in FILE (the two are different constraints, and a record
        // names the one it ran under)
        else if (!strcmp(a, "--json")) {
            const char *v = opt_operand(argc, argv, &i);
            if (v) o->schema_file = v; else o->json_mode = true;
        }
        else if (!strcmp(a, "--context-surgery")) {
            const char *v = opt_operand(argc, argv, &i);
            if (v) o->context_out = v; else o->rewrite_context = true;
        }
        else if (!strcmp(a, "--merge-lora")) {
            const char *v = opt_operand(argc, argv, &i);
            if (v) o->merge_out = v; else o->rewrite_merge = true;
        }
        // one previous-record link, whichever record this run writes
        else if (!strcmp(a, "--record-prev") || !strcmp(a, "--transcript-prev"))
            o->transcript_prev = o->record_prev = cli_next(a, argc, argv, &i);
        else if (!strcmp(a, "--pack-attach")) {
            const char *f = cli_next(a, argc, argv, &i);
            if (o->n_pack_attach == PACK_MAX_ATTACH) {
                fprintf(stderr, "error: --pack-attach: at most %d files\n",
                        PACK_MAX_ATTACH);
                *rc = 1;
                return false;
            }
            o->pack_attach[o->n_pack_attach++] = f;
        }
        else if (!strcmp(a, "--image")) {
            const char *f = cli_next(a, argc, argv, &i);
            if (o->n_images >= 16) {
                fprintf(stderr, "error: --image: at most 16 images per invocation\n");
                *rc = 1;
                return false;
            }
            o->image_paths[o->n_images++] = f;
        }
        else if (!strcmp(a, "--rope")) { if (!parse_rope(o, cli_next(a, argc, argv, &i))) { *rc = 1; return false; } }
        else if (!strcmp(a, "--gpu-route")) {
            const char *v = cli_next(a, argc, argv, &i);
            int mask = gpu_route_parse(v);
            if (mask < 0) {
                fprintf(stderr, "error: --gpu-route expects reference or a comma list of "
                        "tc2, sm80, attn-tile, attn-dec, attn-tc, moe-tc, moe-grouped, moe-limb\n");
                *rc = 1;
                return false;
            }
            gpu_route_pin(mask);   // the process's CUDA arithmetic, over RUNNER_CUDA_*
        }
        else if (!strcmp(a, "--gpu")) {
            const char *v = cli_next(a, argc, argv, &i);
            if (!strcmp(v, "auto")) { o->mp.gpu_mode = GPU_AUTO; o->gpu_requested = true; }
            else if (!strcmp(v, "off")) { o->mp.gpu_mode = GPU_OFF; o->gpu_requested = false; }
            else if (v[0] >= '0' && v[0] <= '9') {
                // A layer count. An explicit 0 means what it says: no layers
                // on the GPU. It used to be the "auto-fit" sentinel, which
                // read as CPU but silently ran full-GPU, and that misreading
                // produced vacuous CPU-vs-GPU certification evidence (GPU
                // compared with GPU). Auto-fit is the default; omit the
                // count to get it.
                int n = (int)int_arg(a, v, 0, 100000);
                o->gpu_requested = n > 0;
                if (n == 0) o->mp.gpu_mode = GPU_OFF;
                else o->mp.gpu_layers_override = n;
            }
            else { fprintf(stderr, "error: --gpu expects auto, off or a layer count\n"); *rc = 1; return false; }
        }
        else if (!strcmp(a, "--kv")) {
            const char *v = cli_next(a, argc, argv, &i);
            o->kv_given = true;
            o->mp.kv_given = true;
            o->mp.kv_q8 = o->mp.kv_fp4 = o->mp.kv_split = false;
            o->mp.kv_f16 = !strcmp(v, "f16");
            o->kv_f32_cli = false;
            o->mp.kv_f32 = o->train_kv_f32;
            if (!strcmp(v, "q8")) o->mp.kv_q8 = true;
            else if (!strcmp(v, "fp4")) o->mp.kv_fp4 = true;
            else if (!strcmp(v, "k8v4")) o->mp.kv_split = true;
            else if (!strcmp(v, "f32")) o->mp.kv_f32 = o->kv_f32_cli = true;
            else if (strcmp(v, "f16")) { fprintf(stderr, "error: --kv expects f16, f32, q8, k8v4 or fp4\n"); *rc = 1; return false; }
        }
        else if (!strcmp(a, "--kv-ring")) {
            const char *v = cli_next(a, argc, argv, &i);
            if (!strcmp(v, "auto")) o->mp.kv_ring = KV_RING_AUTO;
            else if (!strcmp(v, "on")) o->mp.kv_ring = KV_RING_ON;
            else if (!strcmp(v, "off")) o->mp.kv_ring = KV_RING_OFF;
            else { fprintf(stderr, "error: --kv-ring expects auto, on or off\n"); *rc = 1; return false; }
        }
        else if (!strcmp(a, "--moe-prefetch")) {
            const char *v = cli_next(a, argc, argv, &i);
            if (!strcmp(v, "on")) o->mp.moe_prefetch = 1;
            else if (!strcmp(v, "off")) o->mp.moe_prefetch = -1;
            else if (!strcmp(v, "auto")) o->mp.moe_prefetch = 0;
            else { fprintf(stderr, "error: --moe-prefetch expects on, off or auto\n"); *rc = 1; return false; }
        }
        // one draft source per run, named by its spelling: a path, the
        // model's own MTP head, that head from a companion file, or the
        // context itself
        else if (!strcmp(a, "--draft")) {
            const char *v = cli_next(a, argc, argv, &i);
            if (!strcmp(v, "mtp")) { o->mp.mtp = true; o->mtp_on = true; }
            else if (!strncmp(v, "mtp:", 4)) { o->mp.mtp_path = v + 4; o->mp.mtp = true; o->mtp_on = true; }
            else if (!strcmp(v, "lookup")) o->draft_lookup = true;
            else if (!strcmp(v, "off")) o->draft_off = true;
            else o->draft_path = v;
        }
        else if (!strcmp(a, "--mtp"))     { o->mp.mtp = true; o->mtp_on = true; }
        else if (!strcmp(a, "--mtp-file")) { o->mp.mtp_path = cli_next(a, argc, argv, &i); o->mp.mtp = true; o->mtp_on = true; }
        else if (!strcmp(a, "--bare-recipients")) template_set_bare_recipients(true);
        else if (!strcmp(a, "--reasoning-effort")) {
            const char *v = cli_next(a, argc, argv, &i);
            int eff = template_parse_mistral_v15_effort(v);
            if (eff < 0) {
                fprintf(stderr, "error: --reasoning-effort must be low, high or max (got '%s')\n", v);
                *rc = 1;
                return false;
            }
            template_set_default_reasoning_effort(eff);
        }
        else if (!strcmp(a, "--doctor-include-text")) o->doctor = o->doctor_text = true;
        else if (!strcmp(a, "--score")) {
            o->score = true;
            const char *v = opt_operand(argc, argv, &i);
            if (v) o->score_top = (int)int_arg(a, v, 1, 256);
        }
        else if (!strcmp(a, "--lora")) {
            const char *v = cli_next(a, argc, argv, &i);
            if (o->n_loras >= MODEL_MAX_LORAS) {
                fprintf(stderr, "error: at most %d --lora adapters\n", MODEL_MAX_LORAS);
                *rc = 1;
                return false;
            }
            o->lora_paths[o->n_loras] = v;
            o->lora_scales[o->n_loras] = 1.0f;
            o->n_loras++;
            o->lora_path = o->lora_paths[0];
        }
        else if (!strcmp(a, "--lora-scale")) {
            float sc = (float)float_arg(a, cli_next(a, argc, argv, &i), 0, FLT_MAX);
            if (o->n_lora_scales >= MODEL_MAX_LORAS) {
                fprintf(stderr, "error: at most %d --lora-scale values\n", MODEL_MAX_LORAS);
                *rc = 1;
                return false;
            }
            o->raw_lora_scales[o->n_lora_scales++] = sc;
        }
        else if (!strcmp(a, "--adapter")) {
            char *spec = strdup(cli_next(a, argc, argv, &i));
            char *eq = spec ? strchr(spec, '=') : NULL;
            if (!eq || eq == spec || !eq[1]) {
                fprintf(stderr, "error: --adapter wants NAME=PATH\n");
                free(spec);
                *rc = 1;
                return false;
            }
            *eq = 0;
            bool name_ok = strlen(spec) < 64;
            for (const char *c = spec; name_ok && *c; c++)
                name_ok = (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') ||
                          (*c >= '0' && *c <= '9') || *c == '.' || *c == '_' ||
                          *c == '-';
            if (!name_ok) {
                fprintf(stderr, "error: --adapter NAME must be 1 to 63 "
                        "characters of [A-Za-z0-9._-]\n");
                free(spec);
                *rc = 1;
                return false;
            }
            if (o->n_adapters >= 16) {
                fprintf(stderr, "error: at most 16 --adapter\n");
                free(spec);
                *rc = 1;
                return false;
            }
            o->adapter_names[o->n_adapters] = spec;   // lives for the process
            o->adapter_paths[o->n_adapters++] = eq + 1;
        }
        else if (!strcmp(a, "--lr-schedule") && recipe_flag(o, a)) {
            const char *v = cli_next(a, argc, argv, &i);
            if (!strcmp(v, "constant")) o->lr_schedule = 0;
            else if (!strcmp(v, "cosine")) o->lr_schedule = 1;
            else {
                fprintf(stderr, "error: --lr-schedule takes constant or cosine "
                        "(got %s)\n", v);
                *rc = 1;
                return false;
            }
        }
        else if (!strcmp(a, "--train-kv-f32")) { o->train_kv_f32 = true; o->mp.kv_f32 = true; }
        else if (!strcmp(a, "--train-gpu-budget")) {
            o->train_gpu_budget = u64_arg(a, cli_next(a, argc, argv, &i));
            if (!o->train_gpu_budget) {
                fprintf(stderr, "error: --train-gpu-budget expects a byte "
                        "count above 0\n");
                exit(1);
            }
        }
        else if (!strcmp(a, "--train-eval") && recipe_flag(o, a)) {
            if (o->n_eval == (int)(sizeof o->eval_spec / sizeof o->eval_spec[0])) {
                fprintf(stderr, "error: at most %d --train-eval sets\n",
                        (int)(sizeof o->eval_spec / sizeof o->eval_spec[0]));
                *rc = 1;
                return false;
            }
            o->eval_spec[o->n_eval++] = cli_next(a, argc, argv, &i);
        }
        else if (!strcmp(a, "--reserve")) { if (!parse_reserve(o, cli_next(a, argc, argv, &i))) { *rc = 1; return false; } }
        else if (!strcmp(a, "--gpu-layers")) {
            // the older spelling of --gpu N; the same 0-means-off rule
            int n = (int)int_arg(a, cli_next(a, argc, argv, &i), 0, 100000);
            o->gpu_requested = n > 0;
            if (n == 0) o->mp.gpu_mode = GPU_OFF;
            else o->mp.gpu_layers_override = n;
        }
        else if (!strcmp(a, "--cpu-moe")) {
            // Optional argument: a layer count or "auto". A bare --cpu-moe
            // keeps every expert FFN on the host (the original behaviour), so
            // the argument is only consumed when it is unmistakably ours —
            // every other CLI token starts with '-' or is a flag's operand.
            o->mp.cpu_moe = true;
            o->mp.cpu_moe_layers = CPU_MOE_ALL;
            const char *nx = i + 1 < argc ? argv[i + 1] : NULL;
            if (nx && !strcmp(nx, "auto")) {
                o->mp.cpu_moe_layers = CPU_MOE_AUTO;
                i++;
            } else if (nx && nx[0] >= '0' && nx[0] <= '9') {
                o->mp.cpu_moe_layers = (int)int_arg(a, argv[++i], 0, INT_MAX);
            }
        }
        else if (!strcmp(a, "--wait-for-vram")) {
            // optional argument: a bare --wait-for-vram waits the default, 0
            // refuses at once (the non-serve default, spelled out), and
            // anything that is not a number is left for the next iteration
            // to parse as its own flag
            o->mp.vram_wait_secs = 300;
            o->vram_wait_given = true;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9')
                o->mp.vram_wait_secs = (int)int_arg(a, argv[++i], 0, 86400);
        }
        else if (!strcmp(a, "--yield-on-request")) {
            const char *v = opt_operand(argc, argv, &i);
            o->yield_given = true;
            if (!v || !strcmp(v, "on")) o->mp.yield_on_request = true;
            else if (!strcmp(v, "off")) o->mp.yield_on_request = false;
            else { fprintf(stderr, "error: --yield-on-request expects on or off\n"); *rc = 1; return false; }
        }
        else if (!strcmp(a, "--parent-pid")) o->parent_pid = (long)int_arg(a, cli_next(a, argc, argv, &i), 1, LONG_MAX);
        // --info KIND: the questions answered without generating
        else if (!strcmp(a, "--info")) {
            const char *v = cli_next(a, argc, argv, &i);
            if (strcmp(v, "cached") && !o->cached_other) o->cached_other = "--info";
            if (!strcmp(v, "caps")) o->caps = true;
            else if (!strcmp(v, "tools")) o->tool_info = true;
            else if (!strcmp(v, "adapter")) o->adapt_info = true;
            else if (!strcmp(v, "doctor")) o->doctor = true;
            else if (!strcmp(v, "fit")) o->fit_info = true;
            else if (!strcmp(v, "recommend")) o->recommend = true;
            else if (!strcmp(v, "cached")) o->cached = true;
            else { fprintf(stderr, "error: --info expects caps, tools, adapter, doctor, fit, recommend or cached\n"); *rc = 1; return false; }
        }
        else if (!strcmp(a, "--memory") || !strcmp(a, "--ram-share")) {
            const char *v = cli_next(a, argc, argv, &i);
            char *end = NULL;
            double d = strtod(v, &end);
            bool mem = !strcmp(a, "--memory");
            if (!end || *end || !(mem ? d > 0 && d <= 1 << 20 : d >= 0.1 && d <= 1)) {
                fprintf(stderr, "error: %s expects %s, not '%s'\n", a,
                        mem ? "a size in GiB (8, 15.5)" : "a share of the RAM from 0.1 to 1", v);
                *rc = 1;
                return false;
            }
            if (mem) o->memory_gib = d; else o->ram_share = d;
        }
        else if (!strcmp(a, "--version")) {
            printf("runner %s%s\n", RUNNER_VERSION, RUNNER_BUILD_FLAVOR ? " (" RUNNER_BUILD_FLAVOR_STR ")" : "");
            *rc = 0;
            return false;
        }
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            usage_to(stdout, argv[0]);
            *rc = 0;
            return false;
        }
        else { fprintf(stderr, "error: unknown option %s\n", a); usage_pointer(); *rc = 1; return false; }
    }
    return true;
}

// The verbs a line can name, each by the spelling the refusal uses. One
// per run: main() used to resolve two by the order it dispatched them, so
// `-p hi --serve` served and dropped the prompt, and `--score --decide F`
// decided and never scored. A prompt counts as the one-shot verb only when
// no other verb consumes it (--score, --bench-json, --session-out and
// --record read -p; the rest never do).
// One verb of the line, when its option was given.
static void verb_note(const char **names, int *n, int cap, bool given, const char *name) {
    if (given && *n < cap) names[(*n)++] = name;
}

static int cli_verbs(const cli_opts *o, const char **names, int cap) {
    int n = 0;
    verb_note(names, &n, cap, o->interactive, "-i");
    verb_note(names, &n, cap, o->serve, "--serve");
    verb_note(names, &n, cap, o->pull_spec, "--pull");
    verb_note(names, &n, cap, o->rewrite_out || o->quant_out || o->merge_out || o->context_out,
         o->rewrite_out ? "--rewrite" : o->quant_out ? "--quantize"
         : o->merge_out ? "--merge-lora" : "--context-surgery");
    verb_note(names, &n, cap, o->quant_error_out, "--quant-error");
    verb_note(names, &n, cap, o->type_plan_show, "--type-plan-show");
    verb_note(names, &n, cap, o->train_path, "--train");
    verb_note(names, &n, cap, o->dpo_path, "--train-dpo");
    verb_note(names, &n, cap, o->verify_path, "--verify");
    verb_note(names, &n, cap, o->detect_path, "--detect-watermark");
    verb_note(names, &n, cap, o->decide_path, "--decide");
    verb_note(names, &n, cap, o->systemone_path, "--systemone");
    verb_note(names, &n, cap, o->score, "--score");
    verb_note(names, &n, cap, o->doctor, "--info doctor");
    verb_note(names, &n, cap, o->bench_json, "--bench-json");
    verb_note(names, &n, cap, o->resume_path, "--resume");
    verb_note(names, &n, cap, o->tool_info, "--info tools");
    verb_note(names, &n, cap, o->adapt_info, "--info adapter");
    verb_note(names, &n, cap, o->caps, "--info caps");
    verb_note(names, &n, cap, o->fit_info || o->fit_path, o->fit_info ? "--info fit" : "--fit");
    verb_note(names, &n, cap, o->recommend, "--info recommend");
    verb_note(names, &n, cap, o->cached, "--info cached");
    verb_note(names, &n, cap, o->keygen_path, "--keygen");
    verb_note(names, &n, cap, o->sign_record, "--sign-record");
    verb_note(names, &n, cap, o->check_record, "--check-record");
    verb_note(names, &n, cap, o->lineage_path, "--lineage");
    verb_note(names, &n, cap, o->replay_train, "--replay-train");
    verb_note(names, &n, cap, o->unlearn_audit, "--unlearn-audit");
    verb_note(names, &n, cap, o->export_bundle, "--export-bundle");
    verb_note(names, &n, cap, o->check_bundle, "--check-bundle");
    verb_note(names, &n, cap, o->export_pack, "--export-pack");
    verb_note(names, &n, cap, o->check_pack, "--check-pack");
    verb_note(names, &n, cap, o->sign_model, "--sign-model");
    verb_note(names, &n, cap, o->watermark_keygen, "--watermark-keygen");
    return n;
}

// The verbs that read the prompt. Anything else beside -p or -f is a
// prompt that would be accepted and then ignored, the shape this project
// refuses by name.
static bool cli_verb_reads_prompt(const char *verb) {
    return !strcmp(verb, "--score") || !strcmp(verb, "--bench-json");
}

// The merged spellings resolved onto the fields the modes read, the one-verb
// rule, and the defaults a mode implies. Runs on the parsed line before any
// mode does. False with the error printed.
static bool cli_resolve_shape(cli_opts *o) {
    const char *verbs[4];
    int n = cli_verbs(o, verbs, 4);
    if (n > 1) {
        fprintf(stderr, "error: one mode per run: %s and %s are two; give one of them\n",
                verbs[0], verbs[1]);
        return false;
    }
    // --rewrite OUT with its trigger is the older verb that took OUT itself
    if (o->rewrite_merge && o->rewrite_context) {
        fprintf(stderr, "error: --merge-lora and --context-surgery are two rewrites; "
                "one trigger per --rewrite\n");
        return false;
    }
    if ((o->rewrite_merge || o->rewrite_context) && !o->rewrite_out) {
        fprintf(stderr, "error: %s is a --rewrite trigger and needs --rewrite OUT\n",
                o->rewrite_merge ? "--merge-lora" : "--context-surgery");
        return false;
    }
    if (o->rewrite_out) {
        if (o->rewrite_merge) o->merge_out = o->rewrite_out;
        else if (o->rewrite_context) o->context_out = o->rewrite_out;
        else o->quant_out = o->rewrite_out;
    }
    // --record PATH: the receipts directory of a server, the transcript
    // file of anything else
    if (o->record_path) {
        if (o->serve) o->receipts_dir = o->record_path;
        else o->transcript_path = o->record_path;
    }
    if (o->n_images > 0) {
        if (n > 0 && strcmp(verbs[0], "-i") != 0) {
            fprintf(stderr, "error: --image attaches an image to a one-shot run or interactive chat (-i); "
                            "%s does not take --image\n", verbs[0]);
            return false;
        }
        if (o->session_out || o->suspend_after > 0) {
            fprintf(stderr, "error: --image cannot be combined with %s\n",
                    o->session_out ? "--session-out" : "--suspend-after");
            return false;
        }
        if (o->transcript_path) {
            fprintf(stderr, "error: --image cannot be combined with --record/--transcript\n");
            return false;
        }
    }
    // --format shapes the fit's report only (R10.32); --json keeps its
    // generation meaning
    if (o->fit_format) {
        if (!o->fit_info && !o->fit_path) {
            fprintf(stderr, "error: --format shapes the fit's report and needs --info fit or --fit\n");
            return false;
        }
        if (strcmp(o->fit_format, "text") && strcmp(o->fit_format, "json")) {
            fprintf(stderr, "error: --format takes text or json\n");
            return false;
        }
        o->fit_json = !strcmp(o->fit_format, "json");
    }
    // --info fit reads -m's header; the older --fit took the path itself
    if (o->fit_info) {
        if (!o->model_path && o->fit_json) {
            o->fit_no_model = true;   // the JSON fit's refusal object says so
        } else if (!o->model_path) {
            fprintf(stderr, "error: --info fit estimates whether -m fits; give -m PATH\n");
            return false;
        } else {
            o->fit_path = o->model_path;
        }
    }
    if (o->n_loras == 0) {
        if (o->n_lora_scales > 1) {
            fprintf(stderr, "error: multiple --lora-scale values require matching --lora adapters\n");
            return false;
        }
        if (o->n_lora_scales == 1) o->lora_scale = o->raw_lora_scales[0];
    } else if (o->n_lora_scales == 0) {
        for (int li = 0; li < o->n_loras; li++) o->lora_scales[li] = 1.0f;
        o->lora_scale = 1.0f;
    } else if (o->n_lora_scales == 1) {
        for (int li = 0; li < o->n_loras; li++) o->lora_scales[li] = o->raw_lora_scales[0];
        o->lora_scale = o->raw_lora_scales[0];
    } else if (o->n_lora_scales == o->n_loras) {
        for (int li = 0; li < o->n_loras; li++) o->lora_scales[li] = o->raw_lora_scales[li];
        o->lora_scale = o->lora_scales[0];
    } else {
        fprintf(stderr, "error: got %d --lora-scale value(s) for %d --lora adapter(s); "
                        "pass one scale to broadcast or one per adapter\n",
                o->n_lora_scales, o->n_loras);
        return false;
    }
    if (o->n_loras > 1 && o->lora_sig) {
        fprintf(stderr, "error: --lora-sig cannot be combined with multiple --lora adapters; "
                        "place each bundle at <adapter>.sig\n");
        return false;
    }
    // recommend's knobs, refused elsewhere rather than ignored
    if ((o->roster_path || o->memory_gib > 0 || o->ram_share > 0) && !o->recommend) {
        fprintf(stderr, "error: %s shapes runner recommend (--info recommend) and needs it\n",
                o->roster_path ? "--roster" : o->memory_gib > 0 ? "--memory" : "--ram-share");
        return false;
    }
    // the serve-only knobs, refused elsewhere rather than ignored
    if (o->port_given && !o->serve) {
        fprintf(stderr, "error: --port is the server's port and needs --serve\n");
        return false;
    }
    if ((o->score_out || o->score_tokens || o->score_ref || o->score_ids) && !o->score) {
        fprintf(stderr, "error: %s shapes --score's output and needs --score\n",
                o->score_out ? "--score-out" : o->score_tokens ? "--score-tokens"
                : o->score_ref ? "--score-ref" : "--score-ids");
        return false;
    }
    if (o->score_ids && o->prompt) {
        fprintf(stderr, "error: --score-ids scores the file's token ids in place of a "
                "text; drop -p/-f\n");
        return false;
    }
    if (o->ttl_given && !o->serve) {
        fprintf(stderr, "error: --ttl unloads an idle served model and needs --serve\n");
        return false;
    }
    if (o->parallel > 1 && !o->serve && !o->fit_path && !o->fit_no_model) {
        fprintf(stderr, "error: --parallel sizes server slots and needs --serve "
                "(or --info fit, to size for them)\n");
        return false;
    }
    if (o->train_out_given && o->replay_train) {
        fprintf(stderr, "error: runner attest replay verifies the recorded output "
                "hash and does not take --train-out\n");
        return false;
    }
    if (o->unlearn_audit && (!o->unlearn_parent_data || !o->unlearn_dropped)) {
        fprintf(stderr, "error: runner attest unlearn needs --parent-data DATA1 and --dropped D\n");
        return false;
    }
    if ((o->unlearn_parent_data || o->unlearn_dropped) && !o->unlearn_audit) {
        fprintf(stderr, "error: %s is only valid with runner attest unlearn\n",
                o->unlearn_parent_data ? "--parent-data" : "--dropped");
        return false;
    }
    if (!!o->unlearn_parent != !!o->unlearn_drop || (o->unlearn_parent && !o->train_path)) {
        fprintf(stderr, "error: --unlearn PARENT.train.json takes --drop D and --train DATA1 (the parent's data)\n");
        return false;
    }
    if (o->unlearn_parent && (o->dpo_path || o->train_teacher || o->train_resume || o->lora_path || o->replay_train)) {
        fprintf(stderr, "error: --unlearn retrains a fresh cross-entropy adapter from the base: it does not take %s\n",
                o->dpo_path ? "--train-dpo" : o->train_teacher ? "--train-teacher" :
                o->train_resume ? "--train-resume" : o->lora_path ? "--lora" : "runner attest replay");
        return false;
    }
    if ((o->replay_data || o->allow_same_binary) && !o->replay_train && !o->unlearn_audit) {
        fprintf(stderr, "error: %s is only valid with runner attest replay\n",
                o->replay_data ? "--replay-data" : "--allow-same-binary");
        return false;
    }
    // A server under a service manager queues for a held GPU and yields the
    // model when asked; a terminal run fails fast, naming who holds what,
    // and keeps what it loaded. Both spelled out override.
    if (o->serve && !o->vram_wait_given) o->mp.vram_wait_secs = 300;
    if (o->serve && !o->yield_given) o->mp.yield_on_request = true;
    return true;
}

// --trust-key names a key by its hex, by sha256: of its bytes, or by a file
// holding either (runner attest keygen's output as written). A file is read
// here, once, into storage that lives for the process.
static bool cli_resolve_trust_key(cli_opts *o) {
    static char keybuf[8192];
    if (!o->trust_key || !strncmp(o->trust_key, "sha256:", 7)) return true;
    size_t n = 0;
    char *data = plat_read_file(o->trust_key, sizeof keybuf - 1, &n);
    if (!data) return true;   // not a file: the hex itself
    const char *hex = NULL;
    jv *j = json_parse(data, n);
    if (j) hex = jv_str(jv_get(j, "public_key"), NULL);
    if (!hex) {
        // a bare hex (or sha256:) string, trimmed
        char *s = data;
        while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
        char *e = s + strlen(s);
        while (e > s && (e[-1] == ' ' || e[-1] == '\n' || e[-1] == '\r' || e[-1] == '\t')) *--e = 0;
        hex = s;
    }
    bool ok = *hex && strlen(hex) < sizeof keybuf;
    if (ok) { strcpy(keybuf, hex); o->trust_key = keybuf; }
    else {
        fputs("error: --trust-key ", stderr);
        envelope_print_safe(stderr, o->trust_key, 0, "?", false);
        fputs(": the file holds no key\n", stderr);
    }
    if (j) jv_free(j);
    free(data);
    return ok;
}

// The prompt beside a verb that never reads it, refused by name once the
// inputs have resolved (so a missing -f file is still reported as such).
static bool cli_prompt_fits_verb(const cli_opts *o) {
    if (!o->prompt) return true;
    const char *verbs[2];
    int n = cli_verbs(o, verbs, 2);
    if (n == 0 || cli_verb_reads_prompt(verbs[0])) return true;
    if (!strcmp(verbs[0], "--resume")) return true;   // refused by its own rule
    fprintf(stderr, "error: one mode per run: -p (a one-shot prompt) and %s are two; "
            "%s never reads a prompt, and -p or -f go with a one-shot run, --score "
            "or --bench-json\n", verbs[0], verbs[0]);
    return false;
}

// `runner attest <verb> ...` and `runner train DATA ...` are rewrites of the
// flags behind them: the sub-parser takes the verb's positionals and its
// own short option names, maps them, and passes every other token through
// as given, so the flags' own checks, records and tests are what run.
// *argc/*argv become the rewritten line (storage lives for the process);
// returns an exit status when the subcommand ends here (help, a bad verb),
// else -1.
typedef struct { const char *from, *to; } sub_alias;

// Own the rewritten pointer array even when help or a refusal ends the
// subcommand before it can return the array in argv (R6.68.23).
static char **cli_argv_owned;

static void argv_push(char ***out, int *n, int *cap, const char *s) {
    if (*n == *cap) {
        *cap = *cap ? *cap * 2 : 32;
        *out = realloc(*out, sizeof **out * (size_t)*cap);
        if (!*out) { fprintf(stderr, "error: out of memory\n"); exit(1); }
        cli_argv_owned = *out;
    }
    (*out)[(*n)++] = (char *)s;
}

static int cli_expand_subcommand(int *argc, char ***argv) {
    if (*argc < 2) return -1;
    const char *sub = (*argv)[1];
    // runner recommend [--memory GIB] [--ram-share F] [--roster FILE] is
    // --info recommend with the same flags (R10.25); nothing to rename
    if (!strcmp(sub, "recommend") || !strcmp(sub, "cached")) {
        static char info[] = "--info";
        const char *mode = sub;
        char **out = malloc(sizeof *out * (size_t)(*argc + 2));
        if (!out) { fprintf(stderr, "error: out of memory\n"); return 1; }
        cli_argv_owned = out;
        out[0] = (*argv)[0];
        out[1] = info;
        out[2] = (char *)mode;
        for (int k = 2; k < *argc; k++) out[k + 1] = (*argv)[k];
        out[*argc + 1] = NULL;
        *argc += 1;
        *argv = out;
        return -1;
    }
    if (!strcmp(sub, "fit")) {
        static char info[] = "--info", fit_mode[] = "fit", mflag[] = "-m";
        const bool pos_path = (*argc > 2 && (*argv)[2][0] != '-');
        int extra = pos_path ? 3 : 2;
        char **out = malloc(sizeof *out * (size_t)(*argc + extra + 1));
        if (!out) { fprintf(stderr, "error: out of memory\n"); return 1; }
        cli_argv_owned = out;
        int w = 0;
        out[w++] = (*argv)[0];
        out[w++] = info;
        out[w++] = fit_mode;
        int k = 2;
        if (pos_path) {
            out[w++] = mflag;
            out[w++] = (*argv)[k++];
        }
        for (; k < *argc; k++) out[w++] = (*argv)[k];
        out[w] = NULL;
        *argc = w;
        *argv = out;
        return -1;
    }
    if (!strcmp(sub, "serve")) {
        static char sflag[] = "--serve";
        char **out = malloc(sizeof *out * (size_t)(*argc + 1));
        if (!out) { fprintf(stderr, "error: out of memory\n"); return 1; }
        cli_argv_owned = out;
        out[0] = (*argv)[0];
        out[1] = sflag;
        for (int k = 2; k < *argc; k++) out[k] = (*argv)[k];
        out[*argc] = NULL;
        *argv = out;
        return -1;
    }
    if (!strcmp(sub, "run")) {
        char **out = malloc(sizeof *out * (size_t)(*argc));
        if (!out) { fprintf(stderr, "error: out of memory\n"); return 1; }
        cli_argv_owned = out;
        out[0] = (*argv)[0];
        for (int k = 2; k < *argc; k++) out[k - 1] = (*argv)[k];
        out[*argc - 1] = NULL;
        *argc -= 1;
        *argv = out;
        return -1;
    }
    bool attest = !strcmp(sub, "attest"), train = !strcmp(sub, "train");
    if (!attest && !train) return -1;
    char **out = NULL;
    int n = 0, cap = 0;
    argv_push(&out, &n, &cap, (*argv)[0]);
    int i = 2;
    if (*argc == 2 || !strcmp((*argv)[2], "--help") || !strcmp((*argv)[2], "-h")) {
        bool asked = *argc > 2;
        if (attest) usage_attest_to(asked ? stdout : stderr);
        else usage_train_to(asked ? stdout : stderr);
        return asked ? 0 : 1;
    }
    // the verb's positionals, mapped to the flags that took them
    static const sub_alias train_aliases[] = {
        { "--steps", "--train-steps" }, { "--out", "--train-out" },
        { "--ctx", "--train-ctx" }, { "--batch", "--train-batch" },
        { "--resume", "--train-resume" }, { "--eval", "--train-eval" },
        { "--teacher", "--train-teacher" }, { "--logprobs", "--train-logprobs" },
        { "--eot", "--train-eot" }, { "--gpu-budget", "--train-gpu-budget" },
        { "--full", "--train-full" }, { "--kv-f32", "--train-kv-f32" },
        { NULL, NULL },
    };
    static const sub_alias attest_aliases[] = {   // --key per verb, below
        { "--prev", "--record-prev" }, { "--algo", "--keygen-algo" },
        { "--out", "--model-sig" }, { "--envelope", "--pack-envelope" },
        { "--attach", "--pack-attach" }, { "--data", "--replay-data" },
        { "--teacher", "--train-teacher" }, { NULL, NULL },
    };
    const sub_alias *aliases = train ? train_aliases : attest_aliases;
    const char *key_flag = NULL;   // what --key means for this verb
    if (train) {
        const char *data = (*argv)[i++];
        if (data[0] == '-') {
            fprintf(stderr, "error: runner train needs DATA first (runner train --help)\n");
            return 1;
        }
        // --dpo anywhere on the line picks the pair form of DATA
        bool dpo = false;
        for (int k = i; k < *argc; k++) dpo |= !strcmp((*argv)[k], "--dpo");
        argv_push(&out, &n, &cap, dpo ? "--train-dpo" : "--train");
        argv_push(&out, &n, &cap, data);
    } else {
        const char *verb = (*argv)[i++];
        struct { const char *name, *flag, *second, *key; int npos; } const verbs[] = {
            { "keygen", "--keygen", NULL, NULL, 1 },
            { "sign", "--sign-record", NULL, "--sign-key", 1 },
            { "check", "--check-record", NULL, NULL, 1 },
            { "lineage", "--lineage", NULL, NULL, 1 },
            { "replay", "--replay-train", NULL, NULL, 1 },
            { "unlearn", "--unlearn-audit", NULL, NULL, 1 },
            { "bundle", "--export-bundle", "--bundle-out", "--sign-key", 2 },
            { "check-bundle", "--check-bundle", NULL, NULL, 1 },
            { "pack", "--export-pack", "--pack-out", "--sign-key", 2 },
            { "check-pack", "--check-pack", NULL, NULL, 1 },
            { "sign-model", "--sign-model", NULL, "--model-key", 1 },
            { "watermark-keygen", "--watermark-keygen", NULL, NULL, 1 },
            { "detect", "--detect-watermark", NULL, "--watermark", 1 },
        };
        int v = -1;
        for (int k = 0; k < (int)(sizeof verbs / sizeof verbs[0]); k++)
            if (!strcmp(verb, verbs[k].name)) v = k;
        if (v < 0) {
            fprintf(stderr, "error: runner attest: unknown verb %s (runner attest --help)\n", verb);
            return 1;
        }
        if (i < *argc && (!strcmp((*argv)[i], "--help") || !strcmp((*argv)[i], "-h"))) {
            usage_attest_verb_to(stdout, verb);
            return 0;
        }
        key_flag = verbs[v].key;
        for (int k = 0; k < verbs[v].npos; k++) {
            if (i >= *argc || (*argv)[i][0] == '-') {
                fprintf(stderr, "error: runner attest %s needs %s (runner attest --help)\n",
                        verb, verbs[v].npos == 2 ? (k == 0 ? "its input and OUT_DIR" : "OUT_DIR")
                                                 : "its argument");
                return 1;
            }
            argv_push(&out, &n, &cap, k == 0 ? verbs[v].flag : verbs[v].second);
            argv_push(&out, &n, &cap, (*argv)[i++]);
        }
    }
    for (; i < *argc; i++) {
        const char *a = (*argv)[i];
        if (train && !strcmp(a, "--dpo")) continue;
        if (key_flag && !strcmp(a, "--key")) { argv_push(&out, &n, &cap, key_flag); continue; }
        const sub_alias *al = NULL;
        for (const sub_alias *x = aliases; x->from; x++) if (!strcmp(a, x->from)) al = x;
        argv_push(&out, &n, &cap, al ? al->to : a);
    }
    argv_push(&out, &n, &cap, NULL);
    *argc = n - 1;
    *argv = out;
    return -1;
}

// These options shape render_messages() in the stateful chat loop below.
// A one-shot -p is deliberately raw, while server callers select thinking
// per request; accepting the process flags in either mode would promise a
// prompt change and then silently discard it. Validate before any model or
// fit-check I/O so the caller gets the actionable error they caused.
static bool cli_chat_flags_ok(const cli_opts *o) {
    const bool chat_cli = o->interactive || o->n_images > 0;
    if (o->system_prompt && (!chat_cli || o->serve)) {
        fprintf(stderr, "error: --system is only valid with interactive chat"
                        " (-i), without --serve\n");
        return false;
    }
    if (o->thinking != THINK_DEFAULT && (!chat_cli || o->serve)) {
        const char *flag = o->thinking == THINK_ON ? "--think" : "--no-think";
        fprintf(stderr, "error: %s is only valid with interactive chat (-i);"
                        " server requests use enable_thinking\n", flag);
        return false;
    }
    return true;
}

// The record and signing utilities need files, never a model, and answer
// before anything else on the command line is considered. True when one
// ran (or refused) and the process exits with *rc.
static bool run_record_utility(const cli_opts *o, int *rc) {
    if (o->sign_record) {
        if (!o->sign_key) {
            fprintf(stderr, "error: --sign-record needs --sign-key FILE\n");
            *rc = 1;
            return true;
        }
        *rc = record_sign(o->sign_record, o->sign_key, o->record_prev) ? 0 : 1;
        return true;
    }
    if (o->check_record) { *rc = record_check(o->check_record, o->trust_key); return true; }
    if (o->lineage_path) { *rc = lineage_walk(o->lineage_path, o->trust_key); return true; }
    if (o->check_bundle) { *rc = bundle_check(o->check_bundle, o->trust_key); return true; }
    if (o->check_pack) { *rc = pack_check(o->check_pack, o->trust_key); return true; }
    if (o->export_pack || o->pack_out) {
        if (!o->export_pack || !o->pack_out) {
            fprintf(stderr, "error: --export-pack RECEIPTS_DIR and --pack-out "
                    "DIR go together\n");
            *rc = 1;
            return true;
        }
        pack_opts po = { .receipts_dir = o->export_pack, .out_dir = o->pack_out,
                         .model_sig = o->model_sig, .model_pubkey = o->model_pubkey,
                         .envelope = o->pack_envelope, .n_attach = o->n_pack_attach,
                         .sign_key = o->sign_key };
        for (int i = 0; i < o->n_pack_attach; i++) po.attach[i] = o->pack_attach[i];
        *rc = pack_export(&po);
        return true;
    }
    if ((o->pack_envelope || o->n_pack_attach) && !o->export_pack) {
        fprintf(stderr, "error: --pack-envelope and --pack-attach go with "
                "--export-pack\n");
        *rc = 1;
        return true;
    }
    if (o->sign_model || o->model_key) {
        if (!o->sign_model || !o->model_key) {
            fprintf(stderr, "error: --sign-model MODEL and --model-key KEY.pem go "
                    "together\n");
            *rc = 1;
            return true;
        }
        char def[4096];
        const char *out = o->model_sig;
        if (!out) {
            if (strlen(o->sign_model) + 5 > sizeof def) {
                fprintf(stderr, "error: --sign-model: path too long\n");
                *rc = 1;
                return true;
            }
            snprintf(def, sizeof def, "%s.sig", o->sign_model);
            out = def;
        }
        oms_sign_info si;
        if (!oms_sign_file(o->sign_model, o->model_key, out, &si)) { *rc = 1; return true; }
        fputs("signed: ", stdout);
        envelope_print_safe(stdout, out, 0, "?", false);
        printf(" (%s/%s, %d file%s, subject sha256 %s, key hint %s)\n",
               si.curve, si.hash, si.n_resources,
               si.n_resources == 1 ? "" : "s", si.subject_digest, si.key_hint);
        *rc = 0;
        return true;
    }
    if (o->export_bundle || o->bundle_out) {
        if (!o->export_bundle || !o->bundle_out) {
            fprintf(stderr, "error: --export-bundle RECEIPT and --bundle-out "
                    "DIR go together\n");
            *rc = 1;
            return true;
        }
        bundle_opts bo = { .receipt = o->export_bundle, .out_dir = o->bundle_out,
                           .model_sig = o->model_sig, .model_pubkey = o->model_pubkey,
                           .sign_key = o->sign_key };
        *rc = bundle_export(&bo);
        return true;
    }
    if (o->watermark_keygen) {
        uint8_t key[32];
        char id[17];
        if (!plat_random(key, sizeof key)) {
            fprintf(stderr, "error: --watermark-keygen: the OS random generator "
                    "is unavailable\n");
            *rc = 1;
            return true;
        }
        bool ok = wm_key_write(o->watermark_keygen, key, id);
        memset(key, 0, sizeof key);
        if (!ok) {
            fputs("error: --watermark-keygen: cannot create ", stderr);
            envelope_print_safe(stderr, o->watermark_keygen, 0, "?", false);
            fputs(" (an existing key is never overwritten)\n", stderr);
            *rc = 1;
            return true;
        }
        printf("{\"schema_version\":\"xyntetik.runner.watermark_key.v1\","
               "\"key_id\":\"%s\"}\n", id);
        fputs("watermark key -> ", stderr);
        envelope_print_safe(stderr, o->watermark_keygen, 0, "?", false);
        fprintf(stderr, " (keep it private; receipts name it by its id %s)\n", id);
        *rc = 0;
        return true;
    }
    return false;
}

// --watermark loads the key everything this process marks, replays or
// scores with. --detect-watermark over a transcript record is answered
// here from the record's own token ids; over plain text it needs the
// model's tokenizer, so *detect_text keeps the text for after the load.
// True when the process exits with *rc.
static bool cli_watermark_setup(const cli_opts *o, wm_key *wmk, bool *wm_on,
                                char **detect_text, int *rc) {
    if (o->watermark_path) {
        char werr[256];
        if (!wm_key_load(o->watermark_path, wmk, werr, sizeof werr)) {
            fputs("error: --watermark: ", stderr);
            envelope_print_safe(stderr, werr, 0, "?", false);
            fputc('\n', stderr);
            *rc = 1;
            return true;
        }
        *wm_on = true;
    }
    if (o->detect_path) {
        if (!*wm_on) {
            fprintf(stderr, "error: --detect-watermark needs --watermark KEY\n");
            *rc = 1;
            return true;
        }
        size_t dn = 0;
        char *dbuf = text_file_read(o->detect_path, &dn);
        if (!dbuf) {
            fputs("error: --detect-watermark: cannot read ", stderr);
            envelope_print_safe(stderr, o->detect_path, 0, "?", false);
            fputc('\n', stderr);
            *rc = 1;
            return true;
        }
        jv *dj = json_parse(dbuf, dn);
        if (dj && receipt_schema_ok(jv_str(jv_get(dj, "schema_version"), ""))) {
            // a record carries its own token ids and the prompt as context:
            // no tokenizer, no model
            int np = 0, no = 0;
            int32_t *pt = json_token_ids(jv_get(jv_get(dj, "prompt"), "tokens"), &np);
            int32_t *ot = json_token_ids(jv_get(jv_get(dj, "output"), "tokens"), &no);
            int32_t *all = pt && ot ? malloc(sizeof *all * (size_t)(np + no + 1)) : NULL;
            int drc = 3;
            if (!all) {
                fputs("error: --detect-watermark: ", stderr);
                envelope_print_safe(stderr, o->detect_path, 0, "?", false);
                fputs(" has malformed token arrays\n", stderr);
            } else {
                memcpy(all, pt, sizeof *all * (size_t)np);
                memcpy(all + np, ot, sizeof *all * (size_t)no);
                jv *rw = jv_get(dj, "watermark");
                drc = wm_report(wmk, all, np + no, np, "record",
                                rw ? jv_str(jv_get(rw, "key_id"), "") : NULL);
            }
            free(pt); free(ot); free(all);
            jv_free(dj);
            free(dbuf);
            *rc = drc;
            return true;
        }
        jv_free(dj);
        if (!o->model_path) {
            free(dbuf);
            fputs("error: --detect-watermark: ", stderr);
            envelope_print_safe(stderr, o->detect_path, 0, "?", false);
            fputs(" is not a transcript record; scoring a text needs -m MODEL (its tokenizer)\n",
                  stderr);
            *rc = 1;
            return true;
        }
        if (memchr(dbuf, '\0', dn)) {   // the text would end there unseen
            free(dbuf);
            fputs("error: --detect-watermark: ", stderr);
            envelope_print_safe(stderr, o->detect_path, 0, "?", false);
            fputs(" contains a NUL byte\n", stderr);
            *rc = 1;
            return true;
        }
        *detect_text = dbuf;   // tokenized once the model is loaded
    }
    return false;
}

// --keygen writes a signing key and prints its public half.
// --pull owner/repo[:TAG]: what -hf fetches, fetched and verified into the
// cache with no model loaded. stdout carries the result alone (one line, or
// with --json one object); the hf: notes and curl's progress stay on stderr.
static int run_pull(const cli_opts *o) {
    if (o->pull_other) {
        fprintf(stderr, "error: --pull downloads a model and exits; %s cannot be given with it "
                        "(only --json can)\n", o->pull_other);
        return 1;
    }
    char err[1024];
    hf_files got;
    if (!hf_fetch_files(o->pull_spec, "--pull", &got, err, sizeof err)) {
        fprintf(stderr, "error: --pull %s: %s\n", o->pull_spec, err);
        return 1;
    }
    if (o->json_mode) {
        sbuf b = {0};
        sb_lit(&b, "{\"path\": \"");
        sb_esc(&b, got.files[0].path, strlen(got.files[0].path));
        sb_fmt(&b, "\", \"size_bytes\": %lld, \"files\": [", got.total);
        for (int i = 0; i < got.n; i++) {
            const hf_file *f = &got.files[i];
            sb_lit(&b, i ? ", {\"path\": \"" : "{\"path\": \"");
            sb_esc(&b, f->path, strlen(f->path));
            sb_fmt(&b, "\", \"size_bytes\": %lld, \"sha256\": \"%s\", \"verification\": \"%s\"}",
                   f->size, f->sha256, f->verification);
        }
        sb_lit(&b, "]}\n");
        bool ok = !b.failed && fwrite(b.s, 1, b.n, stdout) == b.n && fflush(stdout) == 0;
        free(b.s);
        hf_files_free(&got);
        if (!ok) { fprintf(stderr, "error: --pull: cannot write the result\n"); return 1; }
        return 0;
    }
    printf("%s (%lld bytes%s)\n", got.files[0].path, got.total,
           got.n > 1 ? ", every part" : "");
    hf_files_free(&got);
    return fflush(stdout) == 0 ? 0 : 1;
}

// Offline cache inventory formatting; discovery and hashing live in hfhub.
static int run_cached(const cli_opts *o) {
    hf_cache c;
    char err[512];
    if (!hf_cache_read(o->sizes_only, &c, err, sizeof err)) {
        fprintf(stderr, "error: cached: %s\n", err);
        hf_cache_free(&c); return 1;
    }
    sbuf b = {0};
    if (o->json_mode) {
        sb_lit(&b, "{\"schema_version\":\"xyntetik.runner.cached.v1\",\"cache_root\":");
        sb_str(&b, c.root); sb_lit(&b, ",\"models\":[");
        for (int i = 0; i < c.n; i++) {
            hf_cached_model *m = &c.models[i];
            sb_lit(&b, i ? ",{\"path\":" : "{\"path\":"); sb_str(&b, m->path);
            sb_lit(&b, ",\"repo\":"); sb_str(&b, m->repo);
            sb_lit(&b, ",\"cache_dir\":"); sb_str(&b, m->cache_dir);
            sb_fmt(&b, ",\"size_bytes\":%lld,\"complete\":%s,\"auxiliary\":%s,\"parts_expected\":%u,\"files\":[",
                   m->size, m->complete ? "true" : "false", m->auxiliary ? "true" : "false", m->parts);
            for (int j = 0; j < m->n; j++) {
                hf_cached_file *f = &m->files[j];
                sb_lit(&b, j ? ",{\"path\":" : "{\"path\":"); sb_str(&b, f->path);
                sb_lit(&b, ",\"relative_path\":"); sb_str(&b, f->name);
                sb_fmt(&b, ",\"size_bytes\":%lld,\"sha256\":", f->size);
                sb_str(&b, *f->sha256 ? f->sha256 : NULL);
                sb_lit(&b, ",\"hash_status\":"); sb_str(&b, f->hash_status);
                sb_lit(&b, ",\"listed_sha256\":"); sb_str(&b, *f->listed_sha256 ? f->listed_sha256 : NULL);
                sb_lit(&b, ",\"listed_size_bytes\":");
                if (f->listed_size < 0) sb_lit(&b, "null"); else sb_fmt(&b, "%lld", f->listed_size);
                sb_lit(&b, ",\"listing_match\":");
                sb_lit(&b, f->listing_match < 0 ? "null" : f->listing_match ? "true" : "false");
                sb_lit(&b, "}");
            }
            sb_lit(&b, "]}");
        }
        sb_lit(&b, "],\"errors\":[");
        for (int i = 0; i < c.n_errors; i++) {
            sb_lit(&b, i ? ",{\"path\":" : "{\"path\":"); sb_str(&b, c.errors[i].path);
            sb_lit(&b, ",\"error\":"); sb_str(&b, c.errors[i].message); sb_lit(&b, "}");
        }
        sb_lit(&b, "]}\n");
    } else {
        sb_fmt(&b, "cached: %d model file set%s in %s%s\n", c.n, c.n == 1 ? "" : "s", c.root,
               o->sizes_only ? " (sizes only; no digests computed)" : "");
        for (int i = 0; i < c.n; i++) {
            hf_cached_model *m = &c.models[i];
            sb_fmt(&b, "%s  %lld bytes  %s%s\n", m->path, m->size,
                   m->complete ? "complete" : "incomplete", m->auxiliary ? " auxiliary" : "");
            if (m->parts > 1) sb_fmt(&b, "  %d/%u parts present\n", m->n, m->parts);
            for (int j = 0; j < m->n; j++) {
                hf_cached_file *f = &m->files[j];
                sb_fmt(&b, "  %s  %lld bytes  %s%s\n", f->name, f->size,
                       *f->sha256 ? f->sha256 : f->hash_status,
                       f->listing_match == 0 ? " (cached listing mismatch)" : "");
            }
        }
        for (int i = 0; i < c.n_errors; i++)
            sb_fmt(&b, "error: %s: %s\n", c.errors[i].path, c.errors[i].message);
    }
    int rc = c.n_errors ? 1 : 0;
    if (b.failed || fwrite(b.s, 1, b.n, stdout) != b.n || fflush(stdout) != 0) {
        fprintf(stderr, "error: cached: cannot write inventory\n"); rc = 1;
    }
    free(b.s); hf_cache_free(&c);
    return rc;
}

static int run_keygen(const cli_opts *o) {
    uint8_t seed[32];
    char pub[SIGN_PUBHEX_CAP];
    if (!sign_algo_known(o->keygen_algo)) {
        fprintf(stderr, "error: --keygen-algo: unknown algorithm %s (ed25519 or "
                "ml-dsa-44)\n", o->keygen_algo);
        return 1;
    }
    if (!plat_random(seed, sizeof seed)) {
        fprintf(stderr, "error: --keygen: the OS random generator is unavailable\n");
        return 1;
    }
    bool exists = false;
    if (!signkey_write(o->keygen_path, o->keygen_algo, seed, pub, &exists)) {
        memset(seed, 0, sizeof seed);
        if (exists) {
            fputs("error: --keygen: ", stderr);
            envelope_print_safe(stderr, o->keygen_path, 0, "?", false);
            fputs(" already exists; a signing key is never replaced. Name "
                  "another path, or remove the file yourself to retire that key\n", stderr);
        } else {
            fputs("error: --keygen: cannot write ", stderr);
            envelope_print_safe(stderr, o->keygen_path, 0, "?", false);
            fputc('\n', stderr);
        }
        return 1;
    }
    memset(seed, 0, sizeof seed);
    printf("{\"schema_version\":\"xyntetik.runner.signkey.v1\",\"algo\":\"%s\","
           "\"public_key\":\"%s\"}\n", o->keygen_algo, pub);
    fputs("signing key -> ", stderr);
    envelope_print_safe(stderr, o->keygen_path, 0, "?", false);
    fprintf(stderr, " (keep it private; the %s public key is %s)\n", o->keygen_algo, pub);
    return 0;
}

// A refused draft drops to plain decoding by design, and local CLI modes
// have no machine-readable channel to say so: the note goes to stderr
// beside a zero exit, so a harness collecting stdout records the
// unaccelerated baseline and labels it speculative decoding.
// --draft-required makes that a failed run instead. Serve mode already
// answers the question over the wire, so the flag is refused there rather
// than accepted with no effect.
static bool cli_draft_flags_ok(const cli_opts *o) {
    if (o->draft_required && !o->draft_path) {
        fprintf(stderr, "error: --draft-required needs --draft PATH\n");
        return false;
    }
    if (o->draft_required && o->serve) {
        fprintf(stderr, "error: --draft-required is a local CLI guard; in serve"
                        " mode read draft.active from GET /v1/capabilities\n");
        return false;
    }
    // One draft source per run. The walk takes one proposal per round and
    // the counters attribute it to one source; a second source would either
    // be silently ignored (the accepted-then-ignored shape this project
    // refuses) or need a composition rule nobody has measured.
    if (o->draft_lookup && (o->draft_path || o->mtp_on)) {
        fprintf(stderr, "error: --draft-lookup: one draft source per run; drop "
                        "--draft/--mtp to draft from the context\n");
        return false;
    }
    if (o->draft_off && (o->draft_path || o->mtp_on || o->draft_lookup)) {
        fprintf(stderr, "error: --draft off names no source; drop the other "
                        "--draft/--mtp/--draft-lookup\n");
        return false;
    }
    if (o->mp.no_mtp && o->mtp_on) {
        fprintf(stderr, "error: --no-mtp cannot be combined with --mtp or --draft mtp\n");
        return false;
    }
    return true;
}

static bool cli_gpu_kv_f32_ok(const char *path) {
    if (gpu_kv_f32_ok()) return true;
#ifdef RUNNER_GPU_METAL
    gguf_file g;
    if (path && gguf_open_header(&g, path)) {
        const arch_id arch = arch_find(gguf_get_str(&g, "general.architecture", ""))->id;
        gguf_close(&g);
        return arch == ARCH_INKLING2_LOOP || arch == ARCH_QWEN4EXP;
    }
#else
    (void)path;
#endif
    return false;
}

// Where the model comes from (-m, or -hf fetched to a cached path), the
// prompt (-p unescaped, then -f appended as written, into a buffer
// *owned_prompt owns), whether there is anything to do at all, and the seed.
// True when the process exits with *rc.
static bool cli_resolve_inputs(cli_opts *o, const char *prog, bool have_detect_text,
                               char **owned_prompt, int *rc) {
    // -hf resolves to a cached local file before anything reads model_path,
    // so every mode (-p, -i, --serve, --score, ...) sees a plain path
    if (o->hf_spec) {
        if (o->model_path) {
            fprintf(stderr, "error: use -m or -hf, not both\n");
            *rc = 1;
            return true;
        }
        char herr[1024];
        char *fetched = hf_fetch(o->hf_spec, herr, sizeof herr);
        if (!fetched) {
            fprintf(stderr, "error: -hf %s: %s\n", o->hf_spec, herr);
            *rc = 1;
            return true;
        }
        fprintf(stderr, "hf: %s -> %s\n", o->hf_spec, fetched);
        o->model_path = fetched;   // lives for the process
        transcript_model_source(fetched, hf_source_for(fetched));
    }
    // --verify without -m: a v2 record names its model by base name, found
    // in the working directory (the sha256 is checked before the replay)
    if (!o->model_path && o->verify_path) {
        size_t vn = 0;
        char *vb = plat_read_file(o->verify_path, MAX_INPUT_FILE, &vn);
        jv *vj = vb ? json_parse(vb, vn) : NULL;
        free(vb);
        jv *vm = jv_get(vj, "model");
        const char *name = jv_str(jv_get(vm, "name"), NULL);
        static char found[1024];
        plat_stat_t st;
        if (name && *name && !strcmp(plat_path_base(name), name) &&
            strcmp(name, ".") && strcmp(name, "..") &&
            snprintf(found, sizeof found, "%s", name) < (int)sizeof found &&
            plat_stat(found, &st) == 0) {
            o->model_path = found;
        } else {
            if (!vj) fprintf(stderr, "UNVERIFIABLE: cannot read %s\n", o->verify_path);
            else fprintf(stderr, "UNVERIFIABLE: the record's model is %s (sha256 %s); pass "
                         "it with -m or put it in the working directory\n",
                         name ? name : jv_str(jv_get(vm, "path"), "?"),
                         jv_str(jv_get(vm, "sha256"), "?"));
            jv_free(vj);
            *rc = 3;
            return true;
        }
        jv_free(vj);
    }
    if (!o->model_path) {
        // Someone running runner for the first time needs the usage, and it
        // still ends with the error line. Any other run asked for something,
        // and gets the short form.
        if (o->bare) usage_to(stderr, prog);
        fprintf(stderr, "error: need -m MODEL or -hf REPO[:TAG]\n");
        if (!o->bare) usage_pointer();
        *rc = 1;
        return true;
    }
    // The escapes are -p's (a shell argument cannot hold a newline easily);
    // a file's bytes are the prompt as written, its CRLF line ends read as LF
    // (text_file_read). Unescaping after the append rewrote a file's own
    // backslash sequences, so a scored corpus's "\times" reached the
    // tokenizer as a tab and "imes".
    if (o->prompt) o->prompt = *owned_prompt = unescape(o->prompt);
    if (o->prompt_file) {
        size_t flen = 0;
        char *fdata = text_file_read(o->prompt_file, &flen);
        if (!fdata) { fprintf(stderr, "error: cannot read %s\n", o->prompt_file); *rc = 1; return true; }
        // The prompt is text up to its first NUL wherever it goes next (the
        // tokenizer call, the run record's JSON, --verify), so a file holding
        // one is refused rather than cut there unseen, as training text is.
        if (memchr(fdata, '\0', flen)) {
            fprintf(stderr, "error: prompt file %s contains a NUL byte\n", o->prompt_file);
            free(fdata);
            *rc = 1;
            return true;
        }
        size_t plen = o->prompt ? strlen(o->prompt) : 0;
        if (flen > SIZE_MAX - plen - 1) {   // checked concat length
            fprintf(stderr, "error: prompt is too large\n");
            free(fdata);
            *rc = 1;
            return true;
        }
        char *fbuf = malloc(plen + flen + 1);
        if (!fbuf) { free(fdata); fprintf(stderr, "error: out of memory\n"); *rc = 1; return true; }
        if (o->prompt) memcpy(fbuf, o->prompt, plen);
        memcpy(fbuf + plen, fdata, flen);
        fbuf[plen + flen] = 0;
        free(fdata);
        free(*owned_prompt);
        o->prompt = *owned_prompt = fbuf;
    }
    if (!o->prompt && !o->interactive && !o->serve && !o->quant_out && !o->merge_out &&
        !o->context_out && !o->quant_error_out && !o->type_plan_show &&
        !o->bench_json && !o->doctor && !o->tool_info && !o->adapt_info && !o->train_path && !o->dpo_path && !o->verify_path &&
        !o->decide_path && !o->systemone_path && !have_detect_text && !o->resume_path &&
        !o->score_ids) {
        fprintf(stderr, "error: need -p PROMPT, -i, or --serve\n");
        usage_pointer();
        *rc = 1;
        return true;
    }
    // The seed is mixed into the state the sampler starts from: installed
    // raw, a small seed's first draw was 0.0 and the first sampled token the
    // argmax (sample.h), and 0 was the xorshift64's fixed point, refused by
    // name. The mix is never 0, so every seed, 0 included, is usable; only
    // an absent -s takes the clock. A record replays the STATE it wrote,
    // unmixed.
    if (o->seed_given) {
        o->seed = o->smp.rng;
        o->smp.rng = sampler_seed_state(o->seed);
    }
    if (!o->seed_given) o->smp.rng = (uint64_t)time(NULL) ^ 0x9E3779B97F4A7C15ull;
    return false;
}

static bool cli_prepare_session(cli_opts *o, session_image *simg, int *rc) {
    // R1.3 session images: suspend (--suspend-after N with --session-out),
    // resume (--resume), fork (--resume with --fork-seed). They image the
    // host KV cache and the solo step loop, so they run on the CPU, without
    // speculation, and outside serve / interactive / verify.
    if (o->session_out || o->suspend_after || o->resume_path || o->fork_seed_given) {
        const char *why = NULL;
        if (o->suspend_after && !o->session_out)
            why = "--suspend-after N needs --session-out FILE";
        else if (o->fork_seed_given && !o->resume_path)
            why = "--fork-seed forks a session and needs --resume FILE";
        else if (o->resume_path && o->prompt)
            why = "--resume continues an image's prompt; give no -p";
        else if (o->serve || o->interactive || o->verify_path || o->transcript_path)
            why = "session images are for one-shot runs (not --serve, -i, "
                  "--verify or --transcript)";
        else if (o->draft_path || o->mtp_on || o->draft_lookup)
            why = "session images run the solo step loop: no --draft, --mtp or "
                  "--draft-lookup";
        else if (o->watermark_path)
            why = "an image does not carry a watermark key, so a resume could not "
                  "continue a marked generation: no --watermark";
        else if (!o->resume_path && o->n_predict < 1)
            why = "session images need a finite generation budget (-n N, N >= 1)";
        else if (!o->resume_path && o->suspend_after >= o->n_predict)
            why = "--suspend-after N must stop before the -n budget is spent";
        if (!why && o->session_out) {
            // refused before the load and the generation, not after them;
            // session_write's O_EXCL still closes the race
            FILE *ex = plat_fopen(o->session_out, "rb");
            if (ex) {
                fclose(ex);
                fprintf(stderr, "error: --session-out %s already exists; an "
                        "image is never overwritten\n", o->session_out);
                *rc = 1;
                return true;
            }
        }
        if (why) { fprintf(stderr, "error: %s\n", why); *rc = 1; return true; }
        o->mp.gpu_mode = GPU_OFF;
    }
    // --kv f32 (R6.32) keeps the KV cache in f32 for a measurement. CUDA's
    // attention reads f32 rows, as do the Inkling 2 and Qwen4 Metal routes.
    // The generic Metal kernels need a format they can read.
    if (o->kv_f32_cli && o->mp.gpu_mode != GPU_OFF && !cli_gpu_kv_f32_ok(o->model_path)) {
        fprintf(stderr, "error: --kv f32 runs on the CPU path only with this backend (its GPU "
                "attention kernels read f16, q8_0 and fp4 rows): add --gpu off\n");
        *rc = 1;
        return true;
    }
    if (o->resume_path) {
        // the image fixes everything that shapes the continuation; a flag
        // that would change it is refused, not silently overridden
        const char *fixed = o->seed_given ? "-s" : o->n_given ? "-n" : o->mp.n_ctx ? "-c"
            : o->kv_given ? "--kv"
            : o->ov.has_temp ? "--temp" : o->ov.has_top_k ? "--top-k"
            : o->ov.has_top_p ? "--top-p" : o->ov.has_min_p ? "--min-p"
            : o->ov.has_repeat_penalty ? "--repeat-penalty" : NULL;
        if (fixed) {
            fprintf(stderr, "error: --resume continues under the image's own "
                    "settings; %s would change them%s\n", fixed,
                    o->seed_given ? " (a different continuation is --fork-seed N)" : "");
            *rc = 1;
            return true;
        }
        if (!session_read(o->resume_path, simg)) { *rc = 1; return true; }
        const session_meta *sm = &simg->meta;
        // the image's shape and sampler, as a replay takes a record's
        o->mp.n_ctx = sm->n_ctx;
        o->mp.kv_q8 = !strcmp(sm->kv_type, "q8");
        o->mp.kv_fp4 = !strcmp(sm->kv_type, "fp4");
        o->mp.kv_split = !strcmp(sm->kv_type, "k8v4");
        o->mp.kv_f32 = !strcmp(sm->kv_type, "f32");
        o->ov.temp = sm->temp;                     o->ov.has_temp = true;
        o->ov.top_k = sm->top_k;                   o->ov.has_top_k = true;
        o->ov.top_p = sm->top_p;                   o->ov.has_top_p = true;
        o->ov.min_p = sm->min_p;                   o->ov.has_min_p = true;
        o->ov.repeat_penalty = sm->repeat_penalty; o->ov.has_repeat_penalty = true;
        if (!o->fork_seed_given && sm->rng == 0 && sm->temp > 0) {
            fprintf(stderr, "error: --resume %s: a sampled image without an rng "
                    "state\n", o->resume_path);
            *rc = 1;
            return true;
        }
        // a greedy image records no rng (it is never drawn from); the sampler
        // still wants a nonzero state
        // a fork seed is a caller's seed and is mixed; the image's own rng is
        // a recorded state and is installed as it is
        o->smp.rng = o->fork_seed_given ? sampler_seed_state(o->fork_seed)
                                        : sm->rng ? sm->rng : 1;
        if ((o->json_mode && !sm->json_mode) || (o->ignore_eos && !sm->ignore_eos)) {
            fprintf(stderr, "error: --resume: the image was not generated under "
                    "%s\n", o->json_mode && !sm->json_mode ? "--json" : "--ignore-eos");
            session_image_free(simg);
            *rc = 1;
            return true;
        }
        o->json_mode = sm->json_mode;
        o->ignore_eos = sm->ignore_eos;
        o->n_predict = sm->max_new;
        if (sm->schema_sha256[0]) {
            char have[65];
            if (!o->schema_file || !schema_file_digest(o->schema_file, have) ||
                strcmp(have, sm->schema_sha256) != 0) {
                fprintf(stderr, "error: --resume: the image was generated under a "
                        "JSON schema (sha256 %s); give --json-schema naming that "
                        "schema\n", sm->schema_sha256);
                *rc = 1;
                return true;
            }
        } else if (o->schema_file) {
            fprintf(stderr, "error: --resume: the image was not generated under "
                    "a schema; --json-schema would change what it continues\n");
            *rc = 1;
            return true;
        }
        if (o->suspend_after && o->suspend_after <= sm->generated) {
            fprintf(stderr, "error: --suspend-after %d: the image has already "
                    "generated %d tokens\n", o->suspend_after, sm->generated);
            *rc = 1;
            return true;
        }
        if (o->suspend_after >= sm->max_new) {
            fprintf(stderr, "error: --suspend-after %d must stop before the "
                    "image's budget of %d tokens is spent\n", o->suspend_after,
                    sm->max_new);
            *rc = 1;
            return true;
        }
    }

    return false;
}

// ---- notarized inference D2: parse the transcript BEFORE the load so
// the record's profile (ctx, kv, gpu) and config (sampler, seed) shape
// the replay exactly as they shaped the original. Integrity first: the
// chain hash must re-verify from the raw bytes, or nothing else in the
// file is worth believing (UNVERIFIABLE, exit 3).
//
// True when the record is refused and the process exits with *rc.
static bool cli_prepare_verify(cli_opts *o, const wm_key *wmk, bool wm_on,
                               cli_verify *vr, int *rc) {
    if (o->verify_path) {
        size_t vlen = 0;
        char *vbuf = plat_read_file(o->verify_path, MAX_INPUT_FILE, &vlen);
        if (!vbuf) {
            fprintf(stderr, "UNVERIFIABLE: cannot read %s\n", o->verify_path);
            *rc = 3;
            return true;
        }
        char *cpos = strstr(vbuf, ",\"chain\"");
        char *clast = cpos;
        while (clast && (clast = strstr(clast + 1, ",\"chain\"")) != NULL) cpos = clast;
        if (!cpos) {
            // the chain is found by its bytes, as the runner writes them; a
            // record whose JSON still holds one was re-serialized, and the
            // chain hash and signature cover the bytes it no longer has
            jv *pj = json_parse(vbuf, vlen);
            bool held = pj && jv_get(pj, "chain");
            jv_free(pj);
            fprintf(stderr, held ? "UNVERIFIABLE: the record holds a chain but is not the "
                                   "bytes it was written and signed as (re-serialized: "
                                   "the chain hash covers the runner's compact JSON)\n"
                                 : "UNVERIFIABLE: no chain in record\n");
            free(vbuf); *rc = 3; return true;
        }
        char want[65];
        envelope_data_sha256(vbuf, (size_t)(cpos - vbuf), want);
        vr->rsig = receipt_signature_check(vbuf, vlen, vr->rec_pub);
        vr->rec = json_parse(vbuf, vlen);
        free(vbuf);
        if (!vr->rec) { fprintf(stderr, "UNVERIFIABLE: malformed record\n"); *rc = 3; return true; }
        const char *sv = jv_str(jv_get(vr->rec, "schema_version"), "");
        const char *ch = jv_str(jv_get(jv_get(vr->rec, "chain"), "hash"), "");
        if (!receipt_schema_ok(sv)) {
            fprintf(stderr, "UNVERIFIABLE: schema %s\n", sv); jv_free(vr->rec); *rc = 3; return true;
        }
        if (strcmp(ch, want) != 0) {
            fprintf(stderr, "UNVERIFIABLE: chain hash mismatch (record "
                    "altered after writing)\n");
            jv_free(vr->rec); *rc = 3; return true;
        }
        // Signature and chain link are checked before any replay: a forged
        // or unsigned record must not even get the model loaded for it.
        if (vr->rsig == RSIG_BAD || vr->rsig == RSIG_MALFORMED) {
            fprintf(stderr, "UNVERIFIABLE: %s\n", vr->rsig == RSIG_BAD
                    ? "signature does not verify (record altered or forged)"
                    : "malformed signature object");
            jv_free(vr->rec); *rc = 3; return true;
        }
        if (o->require_signed && vr->rsig != RSIG_OK) {
            fprintf(stderr, "UNVERIFIABLE: --require-signed: the record carries "
                    "no signature\n");
            jv_free(vr->rec); *rc = 3; return true;
        }
        // --trust-key takes the public key as hex, or "sha256:" + the hex
        // SHA-256 of the key bytes (an ML-DSA-44 key is 2624 hex characters;
        // its digest is what fits in a policy file or a command line)
        bool trusted = vr->rsig == RSIG_OK;
        if (trusted && o->trust_key) {
            if (strncmp(o->trust_key, "sha256:", 7) == 0) {
                uint8_t pkb[SIGN_PK_MAX];
                size_t hn = strlen(vr->rec_pub);
                char digest[65] = "";
                for (size_t i = 0; i < hn / 2; i++) {
                    unsigned v = 0;
                    sscanf(vr->rec_pub + 2 * i, "%2x", &v);
                    pkb[i] = (uint8_t)v;
                }
                envelope_data_sha256(pkb, hn / 2, digest);
                trusted = hex_eq_nocase(o->trust_key + 7, digest);
            } else {
                trusted = hex_eq_nocase(o->trust_key, vr->rec_pub);
            }
        }
        if (o->trust_key && !trusted) {
            fprintf(stderr, "UNVERIFIABLE: --trust-key: the record is %s\n",
                    vr->rsig == RSIG_OK ? "signed by a different key" : "unsigned");
            jv_free(vr->rec); *rc = 3; return true;
        }
        snprintf(vr->prev, sizeof vr->prev, "%s",
                 jv_str(jv_get(jv_get(vr->rec, "chain"), "prev"), ""));
        if (o->transcript_prev) {
            char ph[65];
            if (!receipt_chain_hash(o->transcript_prev, ph)) {
                fprintf(stderr, "UNVERIFIABLE: cannot read the chain hash of %s\n",
                        o->transcript_prev);
                jv_free(vr->rec); *rc = 3; return true;
            }
            if (strcmp(ph, vr->prev) != 0) {
                fprintf(stderr, "UNVERIFIABLE: chain link broken: the record's prev "
                        "is not the chain hash of %s\n", o->transcript_prev);
                jv_free(vr->rec); *rc = 3; return true;
            }
        }
        {
            // R1.8.2: a marked record replays only under its own key, and an
            // unmarked one never under a key
            jv *vw = jv_get(vr->rec, "watermark");
            const char *rk = vw ? jv_str(jv_get(vw, "key_id"), "") : NULL;
            const char *why = NULL;
            char wbuf[256];
            if (rk && strcmp(jv_str(jv_get(vw, "scheme"), ""), WM_SCHEME) != 0) {
                snprintf(wbuf, sizeof wbuf, "the output was watermarked with scheme "
                         "\"%.40s\", which this build does not replay",
                         jv_str(jv_get(vw, "scheme"), ""));
                why = wbuf;
            } else if (rk && !wm_on) {
                snprintf(wbuf, sizeof wbuf, "the output was watermarked (key id "
                         "%.16s); replaying it needs that key: verify with "
                         "--watermark naming it", rk);
                why = wbuf;
            } else if (rk && strcmp(rk, wmk->id) != 0) {
                snprintf(wbuf, sizeof wbuf, "--watermark key id %s is not the "
                         "record's watermark key id (%.16s)", wmk->id, rk);
                why = wbuf;
            } else if (!rk && wm_on) {
                why = "--watermark given, but the record's output was not "
                      "watermarked";
            }
            if (why) {
                fprintf(stderr, "UNVERIFIABLE: %s\n", why);
                jv_free(vr->rec);
                *rc = 3;
                return true;
            }
        }
        {
            char why[512];
            if (!replay_constraints_ok(vr->rec, o->json_mode, o->schema_file, o->ignore_eos,
                                       &vr->micro, why, sizeof why)) {
                fprintf(stderr, "UNVERIFIABLE: %s\n", why);
                free(vr->micro);
                vr->micro = NULL;
                jv_free(vr->rec);
                *rc = 3;
                return true;
            }
#if defined(RUNNER_GPU_METAL)
            // R3.72: the recorded tiled steps replay on the tiles, the switch
            // the serving process ran with, unless the verifier set it: =0
            // then shows as a route the replay did not take
            if (vr->micro && !getenv("RUNNER_METAL_BATCH_TILES"))
                plat_setenv("RUNNER_METAL_BATCH_TILES", "1");
#endif
        }
        jv *prof = jv_get(vr->rec, "profile"), *cfg = jv_get(vr->rec, "config");
        jv *ctx_v = jv_get(prof, "ctx"), *batch_v = jv_get(prof, "batch");
        jv *threads_v = jv_get(prof, "threads"), *gpu_v = jv_get(prof, "gpu");
        jv *gpu_layers_v = jv_get(prof, "gpu_layers");
        jv *gpu_window_v = jv_get(prof, "gpu_window");
        double gpu_window_d = jv_num(gpu_window_v, -1);
        jv *gpu_route_v = jv_get(prof, "gpu_route");
        int gpu_route_m = gpu_route_v && gpu_route_v->type == J_STR
                        ? gpu_route_parse(jv_str(gpu_route_v, "")) : -1;
        const char *kv = jv_str(jv_get(prof, "kv"), NULL);
        double ctx_d = jv_num(ctx_v, -1), batch_d = jv_num(batch_v, -1);
        double threads_d = jv_num(threads_v, -1);
        double gpu_layers_d = jv_num(gpu_layers_v, -1);
        jv *rroute_p = jv_get(prof, "route");
        jv *rtokrep_p = rroute_p && rroute_p->type == J_OBJ
                      ? jv_get(rroute_p, "tok_repair") : NULL;
        jv *rtoktot_p = rroute_p && rroute_p->type == J_OBJ
                      ? jv_get(rroute_p, "tok_repair_total") : NULL;
        bool tokrep_bad = false;
        if (rtokrep_p) {
            if (rtokrep_p->type != J_ARR || rtokrep_p->n < 1) {
                tokrep_bad = true;
            } else {
                for (int i = 0; i < rtokrep_p->n; i++) {
                    jv *it = rtokrep_p->items[i];
                    if (!it || it->type != J_NUM || it->num < 0 ||
                        it->num > (double)INT_MAX || it->num != floor(it->num)) {
                        tokrep_bad = true;
                        break;
                    }
                }
            }
        }
        if (rtoktot_p && (!rtokrep_p || rtoktot_p->type != J_NUM ||
                          rtoktot_p->num < (double)rtokrep_p->n ||
                          rtoktot_p->num > (double)INT_MAX ||
                          rtoktot_p->num != floor(rtoktot_p->num)))
            tokrep_bad = true;
        if (!prof || prof->type != J_OBJ || !cfg || cfg->type != J_OBJ ||
            !ctx_v || ctx_v->type != J_NUM || ctx_d < 1 || ctx_d > INT_MAX ||
            ctx_d != (double)(int)ctx_d || !batch_v || batch_v->type != J_NUM ||
            batch_d < 1 || batch_d > ctx_d || batch_d != (double)(int)batch_d ||
            !threads_v || threads_v->type != J_NUM || threads_d < 1 ||
            threads_d > INT_MAX || threads_d != (double)(int)threads_d ||
            !gpu_v || gpu_v->type != J_BOOL || !kv ||
            (gpu_layers_v && (gpu_layers_v->type != J_NUM ||
             gpu_layers_d < 0 || gpu_layers_d > INT_MAX ||
             gpu_layers_d != (double)(int)gpu_layers_d ||
             (gpu_v->b != (gpu_layers_d > 0)))) ||
            (gpu_window_v && (gpu_window_v->type != J_NUM || gpu_window_d < 64 ||
             gpu_window_d > 4096 || gpu_window_d != (double)(int)gpu_window_d ||
             (int)gpu_window_d % 64 != 0)) ||
            (gpu_route_v && gpu_route_m < 0) ||
            (rroute_p && rroute_p->type != J_OBJ) || tokrep_bad ||
            (strcmp(kv, "f16") != 0 && strcmp(kv, "q8") != 0 &&
             strcmp(kv, "fp4") != 0 && strcmp(kv, "k8v4") != 0 && strcmp(kv, "f32") != 0)) {
            fprintf(stderr, "UNVERIFIABLE: malformed execution profile\n");
            jv_free(vr->rec);
            *rc = 3;
            return true;
        }
        // R4.50.13: pin BPE CONTROL->USER_DEFINED repair to match the record.
        // A record without profile.route.tok_repair predates the repair (e.g.
        // v1.22.0) or ran with RUNNER_TOK_REPAIR=0, so replaying it without
        // repair reproduces its exact tokens and output bytes.
        tok_repair_pin(rtokrep_p ? 1 : 0);
        o->mp.n_ctx = (int)ctx_d;
        o->mp.n_batch = (int)batch_d;
        o->n_threads = (int)threads_d;
        o->mp.kv_q8 = strcmp(kv, "q8") == 0;
        o->mp.kv_fp4 = strcmp(kv, "fp4") == 0;
        o->mp.kv_split = strcmp(kv, "k8v4") == 0;
        o->mp.kv_f32 = strcmp(kv, "f32") == 0;
        o->mp.gpu_mode = gpu_v->b ? GPU_AUTO : GPU_OFF;
        if (gpu_layers_v && gpu_layers_d > 0)
            o->mp.gpu_layers_override = (int)gpu_layers_d;
        // the CUDA prompt window the record ran at; a record without one was
        // written before the window was memory-sized, when it was fixed at 64
        o->mp.gpu_window = gpu_window_v ? (int)gpu_window_d : 64;
        // and its arithmetic routes; a record without the field predates them
        // and ran the reference kernels. The record wins over --gpu-route.
        gpu_route_pin(gpu_route_v ? gpu_route_m : 0);
        vr->route = gpu_route_v ? gpu_route_m : 0;
        // R3.39.4: and the draft source it ran. The walk emits plain
        // decoding's tokens, but not along plain decoding's route (on CUDA the
        // head's walk takes no decode graph), so the replay binds the source
        // the record names, whether a flag or the workload default chose it,
        // and never asks whether today's default would. The record wins over
        // --draft here as over --gpu-route; "model" still needs --draft PATH.
        jv *spec_v = jv_get(vr->rec, "speculation");
        const char *rsrc = spec_v ? jv_str(jv_get(spec_v, "source"), "") : "";
        jv *rdef = spec_v ? jv_get(spec_v, "default") : NULL;
        bool rec_default = rdef && rdef->type == J_BOOL && rdef->b;
        if (!strcmp(rsrc, "mtp") || !strcmp(rsrc, "lookup")) {
            bool mtp = !strcmp(rsrc, "mtp");
            o->draft_off = false;
            o->draft_path = NULL;
            o->draft_required = false;
            o->mtp_on = mtp;
            o->mp.mtp = mtp;
            if (!mtp) o->mp.mtp_path = NULL;
            o->draft_lookup = !mtp;
            o->mtp_default = mtp && rec_default;
            o->lookup_default = !mtp && rec_default;
        }
        jv *record_adapter = jv_get(vr->rec, "adapter");
        if (record_adapter && record_adapter->type != J_NULL) {
            jv *scale_v = record_adapter->type == J_OBJ
                            ? jv_get(record_adapter, "scale") : NULL;
            double scale = jv_num(scale_v, -1);
            if (!scale_v || scale_v->type != J_NUM || scale < 0 ||
                scale > FLT_MAX) {
                fprintf(stderr, "UNVERIFIABLE: malformed adapter scale\n");
                jv_free(vr->rec);
                *rc = 3;
                return true;
            }
            o->lora_scale = (float)scale;
        } else if (!record_adapter) {
            fprintf(stderr, "UNVERIFIABLE: missing adapter profile\n");
            jv_free(vr->rec);
            *rc = 3;
            return true;
        }
        // New v1 records carry an exact decimal spelling because this JSON
        // parser stores numbers as doubles.  Keep low legacy seeds working,
        // but refuse to round an older wide seed and call the later mismatch
        // inference divergence: that record is not exactly replayable.
        jv *seed_exact = jv_get(cfg, "seed_u64");
        uint64_t replay_seed = 0;
        bool seed_ok = false;
        if (seed_exact && seed_exact->type == J_STR) {
            seed_ok = parse_u64(seed_exact->str, 1, UINT64_MAX, &replay_seed);
        } else {
            double seed_num = jv_num(jv_get(cfg, "seed"), 0);
            if (seed_num >= 1.0 && seed_num <= 9007199254740992.0) {
                replay_seed = (uint64_t)seed_num;
                seed_ok = seed_num == (double)replay_seed;
            }
        }
        if (!seed_ok) {
            fprintf(stderr, "UNVERIFIABLE: config.seed is not an exact "
                    "nonzero uint64 (wide legacy seeds need seed_u64)\n");
            jv_free(vr->rec);
            *rc = 3;
            return true;
        }
        // the record's seed is the state its sampler started from (the mix
        // of -s since seeds are mixed; the seed itself before, when the two
        // were the same number), so it is installed as it is
        o->smp.rng = replay_seed;
        // The record's sampling config rides the CLI-override mechanism so
        // it survives sampler_resolve's per-model presets. Apply the same
        // finite/range/integrality rules as the CLI before any narrowing.
        double temp, top_p, min_p, repeat_penalty;
        int top_k, replay_n_predict;
        if (!record_num(cfg, "temp", 0, FLT_MAX, &temp) ||
            !record_int(cfg, "top_k", 0, INT_MAX, &top_k) ||
            !record_num(cfg, "top_p", 0, 1, &top_p) ||
            !record_num(cfg, "min_p", 0, 1, &min_p) ||
            !record_num(cfg, "repeat_penalty", FLT_MIN, FLT_MAX,
                        &repeat_penalty) ||
            !record_int(cfg, "n_predict", -1, INT_MAX,
                        &replay_n_predict)) {
            fprintf(stderr, "UNVERIFIABLE: malformed sampling config\n");
            jv_free(vr->rec);
            *rc = 3;
            return true;
        }
        o->ov.temp = (float)temp;                         o->ov.has_temp = true;
        o->ov.top_k = top_k;                              o->ov.has_top_k = true;
        o->ov.top_p = (float)top_p;                       o->ov.has_top_p = true;
        o->ov.min_p = (float)min_p;                       o->ov.has_min_p = true;
        o->ov.repeat_penalty = (float)repeat_penalty;
        o->ov.has_repeat_penalty = true;
        o->n_predict = replay_n_predict;
        // R10.12.3.2: a served turn the server cut from outside the model (a
        // cancel, its deadline, the drain) stopped at a token boundary the
        // model did not choose. The tokens before it are the model's, so the
        // replay generates exactly those and no further.
        jv *vcut = jv_get(jv_get(vr->rec, "serve"), "cut");
        if (vcut) {
            const char *c = jv_str(vcut, "");
            jv *otok = jv_get(jv_get(vr->rec, "output"), "tokens");
            if ((strcmp(c, "cancelled") && strcmp(c, "timeout") && strcmp(c, "shutdown")) ||
                !otok || otok->type != J_ARR || otok->n > replay_n_predict) {
                fprintf(stderr, "UNVERIFIABLE: malformed serve.cut\n");
                jv_free(vr->rec);
                *rc = 3;
                return true;
            }
            o->n_predict = otok->n;
        }
    }

    return false;
}

// The thread count: -t, else a share of the cores for --reserve-cpu (set
// earlier), else the platform's default; the model's own thread settings
// follow from it.
static void cli_resolve_threads(cli_opts *o) {
    if (o->n_threads <= 0) {
        // Default to a physical-core proxy (nc/2 under the 2-way SMT of the
        // many-core x86 boxes this targets), capped: SMT siblings add nothing to
        // compute-bound decode, and min(8, nc) left big boxes idle (3.2x at -t 64
        // against -t 8 on 64 cores). Apple Silicon returns its P-core count.
        o->n_threads = plat_default_thread_count();
        // If the model turns out to be CPU-forced (recurrent qwen3.5 path),
        // model_load may raise a defaulted count to this cap; a pinned -t
        // or CPU reservation leaves it 0 and is never overridden.
        int cap = plat_default_thread_count();
        o->mp.cpu_fallback_threads = cap > o->n_threads ? cap : o->n_threads;
    }
    o->mp.verbose = o->verbose;
    o->mp.n_threads = o->serve ? 1 : o->n_threads; // server slots create their own pools
}

// Flags about the model that are refused before it is opened: a YaRN
// factor that is not one, or one beside --rope-scale, and an unknown
// --chat-template, which *tmpl_override receives as a TMPL_* id.
static bool cli_model_flags_ok(const cli_opts *o, int *tmpl_override) {
    if (o->score_top && !o->score) {
        fprintf(stderr, "error: --score-top adds to --score's report and needs --score\n");
        return false;
    }
    if (o->mp.yarn_factor > 0 && o->mp.yarn_factor <= 1.0f) {
        fprintf(stderr, "error: --yarn-factor must be greater than 1\n");
        return false;
    }
    if (o->mp.yarn_factor > 0 && o->mp.rope_scale > 0) {
        fprintf(stderr, "error: --yarn-factor and --rope-scale cannot be "
                        "used together\n");
        return false;
    }

    // --chat-template resolves HERE, not down in the interactive-chat block.
    // It used to resolve only there, and server mode returns above it, so a
    // documented public flag was accepted on the command line and silently
    // discarded on the path most callers take: forcing a template under
    // --serve produced a byte-identical prompt to auto-detection.
    if (o->tmpl_arg) {
        *tmpl_override = template_from_name(o->tmpl_arg);
        if (*tmpl_override < 0) {
            // previously this fell back to auto-detection without a word,
            // which is the same discard in a smaller place
            fprintf(stderr, "error: unknown --chat-template '%s'; see --help "
                            "for the accepted names\n", o->tmpl_arg);
            return false;
        }
        // A multi-model swap set cannot honour one global template; server_run
        // refuses that combination, where the parsed entry count is known.
    }
    return true;
}

// Why the last feed or generation stopped on a forward that returned no row,
// or NULL when none did: the device (e->fwd_failed: the instance computes no
// more rows) or anything else (e->oom: an allocation, a refusal). Never a
// full context, which the feed checks before it runs a forward.
static const char *cli_fwd_fault(const engine *e) {
    return e->fwd_failed ? "failed on the device"
         : e->oom        ? "failed: out of memory"
                         : NULL;
}

// The same, for a generation that stopped: only the device's failure is
// known to be a forward's. e->oom there may be the sampler's or a
// constraint's allocation (engine_gen_step), so it says only what is known.
static const char *cli_gen_fault(const engine *e) {
    return e->fwd_failed ? "a forward failed on the device"
         : e->oom        ? "out of memory"
                         : NULL;
}

typedef struct {
    const cli_opts         *o;
    const char             *load_path;
    context_surgery_result *sr;
} stage_context_ctx;

static bool stage_context_sidecar(const char *tmp_path, const char *out_path,
                                  char *sidecar_tmp, size_t sidecar_tmp_cap,
                                  char *sidecar_out, size_t sidecar_out_cap,
                                  char *kind_out, size_t kind_cap, void *ud) {
    stage_context_ctx *ctx = ud;
    const cli_opts *o = ctx->o;
    char bsha[65] = "", osha[65] = "";
    if (!envelope_file_sha256(ctx->load_path, bsha) ||
        !envelope_file_sha256(tmp_path, osha)) {
        fprintf(stderr, "error: cannot hash context-surgery artifacts "
                "for the provenance record\n");
        return false;
    }
    sbuf rec = {0};
    sb_lit(&rec, "{\"schema_version\":\"xyntetik.runner.context-surgery.v1\","
                 "\"runner\":\"");
    sb_esc(&rec, RUNNER_VERSION, strlen(RUNNER_VERSION));
    sb_lit(&rec, "\",\"base\":");
    lineage_put_input(&rec, ctx->load_path, bsha);
    sb_fmt(&rec, ",\"source\":{\"context_length\":%u,"
                   "\"original_context_length\":%u,\"yarn_factor\":%.9g},",
           ctx->sr->source_context, ctx->sr->original_context,
           (double)ctx->sr->source_factor);
    sb_fmt(&rec, "\"target\":{\"path\":\"");
    sb_esc(&rec, plat_path_base(out_path), strlen(plat_path_base(out_path)));
    sb_fmt(&rec, "\",\"sha256\":\"%s\",\"context_length\":%d,"
                   "\"original_context_length\":%u,\"yarn_factor\":%.9g},",
           osha, o->mp.n_ctx, ctx->sr->original_context, (double)o->mp.yarn_factor);
    sb_fmt(&rec, "\"tensor_payloads_byte_identical\":%s}\n",
           ctx->sr->tensors_byte_identical ? "true" : "false");
    snprintf(kind_out, kind_cap, "context-surgery");
    bool ok = stage_record(out_path, ".context.json", "context-surgery", &rec,
                           o->sign_key, sidecar_tmp, sidecar_tmp_cap,
                           sidecar_out, sidecar_out_cap);
    free(rec.s);
    return ok;
}

// --context-surgery: rewrite the file's context metadata for a longer
// context under YaRN, and write its provenance record.
static int run_context_surgery(const cli_opts *o, const char *load_path) {
    if (o->quant_out || o->merge_out || o->prune_experts || o->type_plan || o->quant_type ||
        o->remove_sublayer || o->imatrix) {
        fprintf(stderr, "error: --context-surgery does not combine with "
                "quantize, merge, prune, type-plan or imatrix operations\n");
        return 1;
    }
    if (o->mp.n_ctx <= 0 || o->mp.yarn_factor <= 1.0f) {
        fprintf(stderr, "error: --context-surgery requires -c TARGET and "
                "--yarn-factor FACTOR\n");
        return 1;
    }
    context_surgery_result sr;
    stage_context_ctx sctx = { .o = o, .load_path = load_path, .sr = &sr };
    quantize_set_stage_sidecar(stage_context_sidecar, &sctx);
    int rc = context_surgery_gguf(load_path, o->context_out,
                                  (uint32_t)o->mp.n_ctx, o->mp.yarn_factor, &sr);
    quantize_set_stage_sidecar(NULL, NULL);
    return rc;
}

typedef struct {
    const cli_opts *o;
    merge_survival *sv;
} stage_merge_ctx;

static bool stage_merge_sidecar(const char *tmp_path, const char *out_path,
                                char *sidecar_tmp, size_t sidecar_tmp_cap,
                                char *sidecar_out, size_t sidecar_out_cap,
                                char *kind_out, size_t kind_cap, void *ud) {
    stage_merge_ctx *ctx = ud;
    const cli_opts *o = ctx->o;
    char bsha[65] = "", asha[65] = "", osha[65] = "";
    if (!envelope_file_sha256(o->model_path, bsha) ||
        !envelope_file_sha256(o->lora_path, asha) ||
        !envelope_file_sha256(tmp_path, osha)) {
        fprintf(stderr, "error: cannot hash every merge artifact for "
                "the provenance record\n");
        return false;
    }
    sbuf rec = {0};
    sb_lit(&rec, "{\"schema_version\":\"xyntetik.runner.merge.v1\","
                 "\"runner\":\"");
    sb_esc(&rec, RUNNER_VERSION, strlen(RUNNER_VERSION));
    sb_lit(&rec, "\",\"base\":");
    lineage_put_input(&rec, o->model_path, bsha);
    sb_lit(&rec, ",\"adapter\":");
    lineage_put_input(&rec, o->lora_path, asha);
    sb_fmt(&rec, ",\"lora_scale\":%g,\"target\":\"",
           (double)o->lora_scale);
    const char *target = o->quant_type ? o->quant_type : "keep";
    sb_esc(&rec, target, strlen(target));
    sb_lit(&rec, "\",\"merged\":{\"path\":\"");
    sb_esc(&rec, plat_path_base(out_path), strlen(plat_path_base(out_path)));
    sb_lit(&rec, "\",\"sha256\":\""); sb_lit(&rec, osha);
    sb_lit(&rec, "\"}");
    // what the output grid kept of the delta (quants.h
    // merge_survival); absent when no adapted tensor was rewritten
    // delta_retained is null when not finite (R6.68.115), and the block
    // is written whenever the merge measured it, a measure that is not a
    // number included (merge_survival_measured, R6.68.116)
    if (merge_survival_measured(ctx->sv)) {
        sb_fmt(&rec, ",\"survival\":{\"adapted_bytes\":%llu,"
               "\"bytes_changed\":%llu,\"delta_retained\":",
               (unsigned long long)ctx->sv->bytes,
               (unsigned long long)ctx->sv->bytes_changed);
        sb_fix6(&rec, ctx->sv->ret_num / ctx->sv->ret_den);
        sb_fmt(&rec, ",\"min_retained\":%s}",
               o->merge_allow_erased ? "null" : MERGE_MIN_RETAINED_STR);
    }
    sb_lit(&rec, "}\n");
    snprintf(kind_out, kind_cap, "merge");
    bool ok = stage_record(out_path, ".merge.json", "merge", &rec,
                           o->sign_key, sidecar_tmp, sidecar_tmp_cap,
                           sidecar_out, sidecar_out_cap);
    free(rec.s);
    return ok;
}

// --merge-lora: fold an adapter into the base weights at the requested
// precision, refused when the output grid would erase the delta, and write
// the provenance record with what survived.
// Case-insensitive substring helper for companion *mmproj*.gguf auto-discovery.
static bool str_contains_ci(const char *s, const char *sub) {
    size_t m = strlen(sub);
    if (!m) return true;
    for (; *s; s++) {
        size_t i = 0;
        while (i < m && s[i] && tolower((unsigned char)s[i]) == tolower((unsigned char)sub[i])) i++;
        if (i == m) return true;
    }
    return false;
}

static bool str_ends_ci(const char *s, const char *suf) {
    size_t n = strlen(s), m = strlen(suf);
    if (m > n) return false;
    for (size_t i = 0; i < m; i++)
        if (tolower((unsigned char)s[n - m + i]) != tolower((unsigned char)suf[i])) return false;
    return true;
}

// Non-first shard of a multipart GGUF (`*-00002-of-00004.gguf`).
static bool is_nonfirst_gguf_part(const char *base) {
    size_t n = strlen(base);
    const size_t tlen = sizeof("-00000-of-00000.gguf") - 1;
    if (n <= tlen) return false;
    const char *p = base + n - tlen;
    if (p[0] != '-' || strncmp(p + 6, "-of-", 4) != 0) return false;
    for (int i = 1; i <= 5; i++) if (!isdigit((unsigned char)p[i])) return false;
    for (int i = 10; i <= 14; i++) if (!isdigit((unsigned char)p[i])) return false;
    return atoi(p + 1) > 1;
}

// Auto-discover a unique sibling `*mmproj*.gguf` next to `load_path` (or from
// `-hf`'s repository listing when 0 local siblings exist). Returns malloc'd
// path ONLY when strictly 1 candidate exists; `*out_matches` receives count.
static char *discover_sibling_mmproj(const cli_opts *o, const char *load_path, int *out_matches) {
    if (out_matches) *out_matches = 0;
    if (!load_path || !*load_path) return NULL;
    const char *base_model = plat_path_base(load_path);
    size_t dir_len = (size_t)(base_model - load_path);
    char dir[2048];
    if (dir_len == 0) {
        strcpy(dir, ".");
    } else {
        while (dir_len > 1 && (load_path[dir_len - 1] == '/' || load_path[dir_len - 1] == '\\'))
            dir_len--;
        if (dir_len >= sizeof dir) return NULL;
        memcpy(dir, load_path, dir_len);
        dir[dir_len] = 0;
    }

    plat_dir *d = plat_opendir(dir);
    char *found = NULL;
    int matches = 0;
    if (d) {
        const char *ent;
        while ((ent = plat_readdir(d)) != NULL) {
            if (ent[0] == '.' || !strcmp(ent, base_model)) continue;
            if (!str_ends_ci(ent, ".gguf") || !str_contains_ci(ent, "mmproj")) continue;
            if (is_nonfirst_gguf_part(ent)) continue;
            char cand[2560];
            char sep = strchr(dir, '\\') ? '\\' : '/';
            if (snprintf(cand, sizeof cand, "%s%c%s", dir, sep, ent) >= (int)sizeof cand) continue;
            plat_stat_t st;
            if (plat_stat(cand, &st) != 0 || (st.st_mode & S_IFMT) != S_IFREG) continue;
            matches++;
            if (matches == 1) found = strdup(cand);
            else { free(found); found = NULL; }
        }
        plat_closedir(d);
    }
    if (matches == 0 && o && o->hf_spec) {
        char hferr[256] = "";
        int hf_m = 0;
        found = hf_fetch_mmproj(o->hf_spec, &hf_m, hferr, sizeof hferr);
        matches = hf_m;
    }
    if (out_matches) *out_matches = matches;
    return matches == 1 ? found : NULL;
}

static int run_merge_lora(const cli_opts *o) {
    if (!o->lora_path) {
        fprintf(stderr, "error: --merge-lora requires --lora ADAPTER\n");
        return 1;
    }
    if (o->quant_out || o->prune_experts || o->type_plan || o->remove_sublayer ||
        o->imatrix) {
        fprintf(stderr, "error: --merge-lora does not combine with "
                "--quantize, --prune-experts, --type-plan or --imatrix\n");
        return 1;
    }
    // default keep: the merged artifact mirrors the base's own
    // per-tensor precision unless a different output type is asked for
    int tt = o->quant_type ? quantize_type_from_name(o->quant_type) : T_KEEP;
    if (tt == -2) {
        fprintf(stderr, "error: --quant '%s' is not a writable type (one of "
                QUANT_TYPE_NAMES ")\n", o->quant_type);
        return 1;
    }
    merge_survival sv = {0};
    stage_merge_ctx mctx = { .o = o, .sv = &sv };
    quantize_set_stage_sidecar(stage_merge_sidecar, &mctx);
    int rc = merge_lora_gguf(o->model_path, o->lora_path, o->lora_scale,
                             o->merge_out, tt,
                             o->merge_allow_erased ? -1.0f : MERGE_MIN_RETAINED,
                             &sv);
    quantize_set_stage_sidecar(NULL, NULL);
    return rc;
}

// --quantize, with --quant, --type-plan, --prune-experts or
// --remove-sublayer: rewrite the file and write its provenance record.
// Whether two paths name one file. Where the platform reports a file's
// identity, the device and the inode decide (two mounted copies with the
// same inode on different volumes are two files). Where it reports no inode
// (Windows' fallback, 0) the canonical paths decide, so an alias such as
// m.gguf and its absolute path still reads as one. RUNNER_TEST_NO_INODE takes
// that branch on any host, for the tests.
static bool same_file(const char *a, const char *b) {
    if (!strcmp(a, b)) return true;
    plat_stat_t sa, sb;
    if (plat_stat(a, &sa) != 0 || plat_stat(b, &sb) != 0) return false;
    if (sa.st_ino != 0 && sb.st_ino != 0 && !getenv("RUNNER_TEST_NO_INODE"))
        return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
    char ca[4096], cb[4096];
    if (!plat_realpath(a, ca, sizeof ca) || !plat_realpath(b, cb, sizeof cb)) return false;
#ifdef _WIN32
    return _stricmp(ca, cb) == 0;   // NTFS names are case-blind
#else
    return strcmp(ca, cb) == 0;
#endif
}

typedef struct {
    const cli_opts *o;
    const char     *bsha;
    const char     *xsha;
} stage_quantize_ctx;

static bool stage_quantize_sidecar(const char *tmp_path, const char *out_path,
                                   char *sidecar_tmp, size_t sidecar_tmp_cap,
                                   char *sidecar_out, size_t sidecar_out_cap,
                                   char *kind_out, size_t kind_cap, void *ud) {
    stage_quantize_ctx *ctx = ud;
    const cli_opts *o = ctx->o;
    char osha[65] = "";
    if (!envelope_file_sha256(tmp_path, osha)) {
        fprintf(stderr, "error: cannot hash the rewrite's files for the "
                "provenance record\n");
        return false;
    }
    const char *target = o->quant_type ? o->quant_type
                       : o->type_plan ? "plan"
                       : (o->prune_experts || o->remove_sublayer) ? "keep" : "q4_0";
    sbuf rec = {0};
    sb_lit(&rec, "{\"schema_version\":\"xyntetik.runner.quant.v1\","
                 "\"runner\":\"");
    sb_esc(&rec, RUNNER_VERSION, strlen(RUNNER_VERSION));
    sb_lit(&rec, "\",\"build\":{\"binary_sha256\":\"");
    sb_lit(&rec, ctx->xsha);
    sb_lit(&rec, "\"},\"base\":");
    lineage_put_input(&rec, o->model_path, ctx->bsha);
    sb_lit(&rec, ",\"target\":\"");
    sb_esc(&rec, target, strlen(target));
    sb_lit(&rec, "\"");
    // what the rewrite did beside what it was asked: a scope or a declined
    // conversion leaves tensors at their type, and the target alone hid it
    const quantize_report *qr = quantize_last_report();
    sb_fmt(&rec, ",\"tensors\":{\"converted\":%llu,\"kept\":%llu}",
           (unsigned long long)qr->converted, (unsigned long long)qr->kept);
    if (qr->requant_only) {
        sb_lit(&rec, ",\"requant_only\":\"");
        sb_esc(&rec, qr->requant_only, strlen(qr->requant_only));
        sb_lit(&rec, "\"");
    }
    if (qr->force_requant) sb_lit(&rec, ",\"force_requant\":true");
    if (qr->kquant_refine) sb_lit(&rec, ",\"kquant_refine\":true");
    if (qr->nvfp4_imatrix) sb_lit(&rec, ",\"nvfp4_imatrix\":true");
    if (o->prune_experts) {
        sb_lit(&rec, ",\"prune_experts\":");
        lineage_put_input(&rec, o->prune_experts, NULL);
    }
    if (o->type_plan) {
        sb_lit(&rec, ",\"type_plan\":");
        lineage_put_input(&rec, o->type_plan, NULL);
    }
    if (o->imatrix) {   // R4.7.2: the calibration that shaped the rounding
        sb_lit(&rec, ",\"imatrix\":");
        lineage_put_input(&rec, o->imatrix, NULL);
    }
    if (o->remove_sublayer) {
        sb_lit(&rec, ",\"remove_sublayer\":\"");
        sb_esc(&rec, o->remove_sublayer, strlen(o->remove_sublayer));
        sb_lit(&rec, "\"");
    }
    sb_lit(&rec, ",\"output\":{\"path\":\"");
    sb_esc(&rec, plat_path_base(out_path), strlen(plat_path_base(out_path)));
    sb_lit(&rec, "\",\"sha256\":\""); sb_lit(&rec, osha);
    sb_lit(&rec, "\"}}\n");
    snprintf(kind_out, kind_cap, "quantize");
    bool ok = stage_record(out_path, ".quant.json", "quantize", &rec,
                           o->sign_key, sidecar_tmp, sidecar_tmp_cap,
                           sidecar_out, sidecar_out_cap);
    free(rec.s);
    return ok;
}

// R4.55 --type-plan-show: what --rewrite with this --type-plan would write, per tensor, as JSON lines; nothing written
static int run_type_plan_show(const cli_opts *o) {
    if (!o->type_plan) {
        fprintf(stderr, "error: --type-plan-show needs --type-plan PLAN.json\n");
        return 1;
    }
    if (o->quant_out || o->merge_out || o->quant_error_out || o->context_out || o->quant_type || o->prune_experts ||
        o->remove_sublayer) {
        fprintf(stderr, "error: --type-plan-show writes nothing and shows the plan alone: drop --rewrite / --quantize, "
                "--quant, --quant-error, --prune-experts and --remove-sublayer\n");
        return 1;
    }
    quantize_set_type_plan_strict(o->type_plan_strict);
    return quantize_type_plan_show(o->model_path, o->type_plan);
}

static int run_quantize(const cli_opts *o) {
    int tt;
    // --type-plan decides the type PER TENSOR, so a whole-file --quant
    // alongside it is an instruction with nowhere to go: the plan branch
    // in quantize_gguf_plan never reads it, and the summary line then
    // named a type nothing had been written in. Refused rather than
    // dropped, the same call --merge-lora + --type-plan already makes.
    if (o->type_plan_strict && !o->type_plan) {
        fprintf(stderr, "error: --type-plan-strict needs --type-plan\n");
        return 1;
    }
    quantize_set_type_plan_strict(o->type_plan_strict);
    if (o->quant_type && o->type_plan) {
        fprintf(stderr, "error: --quant and --type-plan cannot be used "
                "together: the plan decides every tensor's type, so "
                "--quant would be silently ignored. Put the whole-file "
                "type in the plan's \"default\".\n");
        return 1;
    }
    if (o->quant_type) {
        tt = quantize_type_from_name(o->quant_type);
        if (tt == -2) {
            fprintf(stderr, "error: --quant '%s' is not a writable "
                    "type (one of " QUANT_TYPE_NAMES ")\n", o->quant_type);
            return 1;
        }
    } else {
        // No --quant given: --prune-experts alone means "just prune,
        // don't touch anyone's precision" (T_KEEP); with neither flag
        // this is plain --quantize, whose long-standing default is q4_0.
        tt = (o->prune_experts || o->remove_sublayer) ? T_KEEP : T_Q4_0;
    }
    if (!quantize_set_imatrix(o->imatrix)) return 1;
    quantize_set_threads(o->n_threads > 0 ? o->n_threads : plat_cpu_count());
    // R17.1: the rewrite leaves its record like merge and training do --
    // the input and output by sha256, every option that shaped the
    // bytes, and the building binary -- so the file's lineage can be
    // walked back (--lineage). The input is hashed before the rewrite: an
    // in-place one (-m F --quantize F) installs over it, and hashed after,
    // the record named the output as its own parent.
    char bsha[65] = "", xsha[65] = "";
    if (!envelope_file_sha256(o->model_path, bsha)) {
        // the first open of the input: a missing file fails here, as the
        // rewrite's own open would
        fprintf(stderr, "error: cannot open %s to hash it for the rewrite's "
                "provenance record\n", o->model_path);
        quantize_set_imatrix(NULL);
        return 1;
    }
    char *exe_path = plat_executable_path();
    bool exe_ok = exe_path && envelope_file_sha256(exe_path, xsha);
    free(exe_path);
    if (!exe_ok) {
        fprintf(stderr, "error: cannot hash the rewrite's files for the "
                "provenance record\n");
        quantize_set_imatrix(NULL);
        return 1;
    }
    // The record links the record the input came with (lineage_put_input).
    // A second in-place rewrite would write its own record over that very
    // file, and the link would name a record that no longer exists: refuse
    // it before anything is written.
    char linked[4096], own_rec[4096];
    snprintf(own_rec, sizeof own_rec, "%s.quant.json", o->quant_out);
    if (lineage_sidecar(o->model_path, linked, sizeof linked) && same_file(linked, own_rec)) {
        fprintf(stderr, "error: this rewrite's record would overwrite %s, the record of how %s "
                "was made, which it links; write the rewrite to a new file\n",
                plat_path_base(linked), plat_path_base(o->model_path));
        quantize_set_imatrix(NULL);
        return 1;
    }
    stage_quantize_ctx qctx = { .o = o, .bsha = bsha, .xsha = xsha };
    quantize_set_stage_sidecar(stage_quantize_sidecar, &qctx);
    int qrc = quantize_gguf_plan(o->model_path, o->quant_out, tt, o->prune_experts,
                                 o->type_plan, o->remove_sublayer);
    quantize_set_stage_sidecar(NULL, NULL);
    quantize_set_imatrix(NULL);
    return qrc;
}

// Serve-only flags refused without --serve, and the receipt, KV snapshot
// and session stores configured when they are given.
static bool cli_configure_serving(const cli_opts *o) {
    if (o->receipts_dir && !o->serve) {
        fprintf(stderr, "error: --receipts writes one receipt per served "
                "request and needs --serve (--record PATH is the transcript "
                "of a one-shot run and the receipts directory of a server)\n");
        return false;
    }
    if (o->receipts_keep && !o->receipts_dir) {
        fprintf(stderr, "error: --record-keep keeps the newest receipts and needs "
                "--serve --record DIR\n");
        return false;
    }
    if (o->receipts_dir) {
        receipts_cfg rcfg = { .dir = o->receipts_dir, .keep = o->receipts_keep,
                              .sign_key = o->sign_key };
        if (!receipts_configure(&rcfg)) return false;
    }
    if (o->kv_snapshots && !o->serve) {
        fprintf(stderr, "error: --kv-snapshots saves and loads named contexts "
                "and needs --serve\n");
        return false;
    }
    if (o->kv_snapshots && !kvsnap_configure(o->kv_snapshots, o->sign_key, o->trust_key)) return false;
    if (o->kv_snapshots_auto && !o->kv_snapshots) {
        fprintf(stderr, "error: --kv-snapshots-auto keeps its snapshots in the "
                "--kv-snapshots directory; name one\n");
        return false;
    }
    if (o->kv_snapshots_auto && !kvsnap_auto_configure(o->kv_snapshots_auto)) return false;
    if (o->sessions_path && !o->serve) {
        fprintf(stderr, "error: --sessions keeps the server's session images "
                "and needs --serve (the CLI uses --session-out / --resume)\n");
        return false;
    }
    if (o->sessions_path && !sessions_configure(o->sessions_path)) return false;
    // these three need the model digest on a request's path: take it at load
    provenance_hash_at_load(o->receipts_dir || o->kv_snapshots || o->sessions_path);
    if (o->n_adapters && !o->serve) {
        fprintf(stderr, "error: --adapter routes adapters per request and "
                "needs --serve (use --lora for a one-shot run)\n");
        return false;
    }
    if (o->n_adapters && o->lora_path) {
        fprintf(stderr, "error: --adapter and --lora are exclusive: --lora "
                "installs one adapter for every request; serve it as --adapter "
                "NAME=PATH and name it per request instead\n");
        return false;
    }
    return true;
}

// --quant-error OUT.jsonl (R4.7.3): what each --quant type would cost each
// tensor a rewrite quantizes, measured with the rewrite's own writers (and
// --imatrix's weights when given); scripts/type-plan-by-sensitivity.py turns
// the report into a --type-plan. Writes no model.
static int run_quant_error(const cli_opts *o) {
    if (o->prune_experts || o->type_plan || o->remove_sublayer || o->lora_path) {
        fprintf(stderr, "error: --quant-error measures the file as it is; it does "
                "not combine with --prune-experts, --type-plan, --remove-sublayer "
                "or --lora\n");
        return 1;
    }
    if (!o->quant_type) {
        fprintf(stderr, "error: --quant-error needs --quant T1,T2,... (the types "
                "to cost, e.g. q4_0,q3_k)\n");
        return 1;
    }
    int types[16], n = 0;
    char buf[256];
    snprintf(buf, sizeof buf, "%s", o->quant_type);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        int t = quantize_type_from_name(tok);
        if (t < 0 || n == 16) {
            fprintf(stderr, "error: --quant-error: '%s' is not a writable type (one of "
                    QUANT_TYPE_NAMES ", keep excepted)\n", tok);
            return 1;
        }
        types[n++] = t;
    }
    if (!quantize_set_imatrix(o->imatrix)) return 1;
    int rc = quantize_error_report_threads(o->model_path, types, n, o->quant_error_out,
                                           o->n_threads > 0 ? o->n_threads : plat_cpu_count());
    quantize_set_imatrix(NULL);
    return rc;
}

// Every flag that only has meaning while rewriting a file. Reaching here
// means --quantize was not given, and the block above is their only
// reader, so any of them is an instruction that would otherwise be
// silently dropped — the same discard --chat-template was fixed for, in a
// place where the user believes they asked for a different file on disk.
static bool cli_rewrite_flags_ok(const cli_opts *o) {
    const char *orphan = o->prune_experts ? "--prune-experts"
                       : o->remove_sublayer ? "--remove-sublayer"
                       : o->type_plan     ? "--type-plan"
                       : o->imatrix       ? "--imatrix"
                       : o->quant_type    ? "--quant"
                       : NULL;
    if (orphan) {
        fprintf(stderr, "error: %s shapes a rewrite and requires --rewrite OUT\n",
                orphan);
        return false;
    }
    if (o->merge_allow_erased) {
        fprintf(stderr, "error: --merge-allow-erased requires --rewrite OUT --merge-lora\n");
        return false;
    }
    return true;
}

// R17.2: refuse a model that carries no passing evaluation of the asked
// kind, made for this very file (scripts/eval-record.py writes them)
static bool cli_require_eval_ok(const cli_opts *o, const char *load_path) {
    if (o->require_eval) {
        char why[512];
        if (!lineage_require_eval(load_path, o->require_eval, o->trust_key, why, sizeof why)) {
            fputs("error: --require-eval ", stderr);
            envelope_print_safe(stderr, o->require_eval, 0, "?", false);
            fputs(": ", stderr);
            envelope_print_safe(stderr, why, 0, "?", false);
            fputc('\n', stderr);
            return false;
        }
        fputs("eval: ", stderr);
        envelope_print_safe(stderr, load_path, 0, "?", false);
        fputs(".eval.", stderr);
        envelope_print_safe(stderr, o->require_eval, 0, "?", false);
        fputs(".json passes for this file\n", stderr);
    }
    return true;
}

// --tool-info: one JSON line naming this model's native tool-call
// protocol, resolved from its chat template exactly as the chat surface
// would (honouring --chat-template). stdout is JSON-only.
static int run_tool_info(const cli_opts *o, cli_run *rt, int tmpl_override) {
    int ti_tmpl = tmpl_override >= 0 ? tmpl_override
                : template_detect(gguf_get_str(&rt->m.gf,
                                  "tokenizer.chat_template", NULL), &rt->tok);
    bool native = false;
    const char *fam = tool_family_for(ti_tmpl, &native);
    // The template family is named too: which renderer the chat
    // surface would use is the first question a golden pass asks of
    // a file, and a fallback is a finding, not a default. So is the
    // sampling preset a request without sampling fields is served
    // with (resolved as the load does; --temp and friends aside).
    char ti_ident[256];
    sampler_ident(gguf_get_str(&rt->m.gf, "general.name", NULL), rt->m.path,
                  ti_ident, sizeof(ti_ident));
    printf("{\"tool_family\":\"%s\",\"native_tool_protocol\":%s,"
           "\"template\":\"%s\",\"sampling_preset\":\"%s\"}\n",
           fam, native ? "true" : "false", template_name(ti_tmpl),
           sampler_preset_for(rt->m.arch, ti_ident, ti_tmpl)->name);
    cli_cleanup(NULL, NULL, &rt->tok, &rt->m);
    return 0;
}

// --adapt-info (R8.9.1): inference, serving an adapter and training
// one are three capabilities with three admission lists. One JSON
// line says which of the last two this file has and, when not, the
// sentence the real operation would refuse with. stdout is JSON-only.
static const char *qwen4_train_kv_refusal(const model_params *p) {
    return p->kv_q8 || p->kv_split || p->kv_fp4 ? "Qwen4 LoRA training requires f16 or f32 KV" : NULL;
}

static int run_adapt_info(const cli_opts *o, cli_run *rt) {
    char why_s[256] = "", why_t[256] = "";
    bool can_s = model_lora_serve_supported(&rt->m, why_s, sizeof why_s);
    bool can_t = model_lora_train_supported(&rt->m, why_t, sizeof why_t);
    if (can_t && !strcmp(rt->m.arch, "qwen4exp")) {
        const char *reason = qwen4_train_kv_refusal(&o->mp);
        if (reason) {
            can_t = false;
            snprintf(why_t, sizeof why_t, "%s", reason);
        }
    }
    char gname[128] = "";
    bool gpu_there = gpu_available(gname, (int)sizeof gname);
    sbuf r = {0};
    sb_lit(&r, "{\"architecture\":\"");
    sb_esc(&r, rt->m.arch, strlen(rt->m.arch));
    sb_fmt(&r, "\",\"adapter_serving\":{\"supported\":%s,\"reason\":",
           can_s ? "true" : "false");
    if (can_s) sb_lit(&r, "null");
    else { sb_lit(&r, "\""); sb_esc(&r, why_s, strlen(why_s)); sb_lit(&r, "\""); }
    // the device applies the adapter on its own blocks where the
    // backend has the kernels; otherwise serving means --gpu off
    // inkling2_loop: Metal's fast route adds the deltas on the device (dev_lora); elsewhere they are host code
    bool can_device = can_s && gpu_there && (!rt->m.ink2 || model_inkling2_lora_device(&rt->m)) &&
                      (!rt->m.qwen35 || gpu_qwen35_ok());
    // nemochonk's Metal and sm_120 CUDA device routes apply the adapter themselves (gpu_nc_lora_apply);
    // --info adapter loads with GPU_OFF, so probe gpu_nc_open() directly without allocating model arenas.
    if (rt->m.nemochonk && can_device) {
        gpu_nc *nc_probe = gpu_nc_open();
        can_device = nc_probe != NULL;
        if (nc_probe) gpu_nc_close(nc_probe);
    }
    if (rt->m.kimi) can_device = false;
#ifdef RUNNER_GPU_METAL
    // Metal can serve the direct query projection, but not the split q-lora pair.
    if (rt->m.deepseek2 && rt->m.mla_q_lora) can_device = false;
    // Check the whole hybrid. Its mixer may have hooks even when the
    // expert layers force the model onto the CPU.
    if (rt->m.granite_hybrid || rt->m.nemotron_h) can_device = can_device && gpu_takes(&rt->m, false);
    // qwen35's adapter rides the device forward, so only where the backend takes the model (not qwen4exp's
    // hyper-connections, an MTP draft, a wide head or a Q bias)
    if (rt->m.qwen35) can_device = can_device && gpu_takes(&rt->m, false);
    // qwen4exp's products route adds the deltas on the device beside its products (model_qwen4_lora_device: the route
    // requested for this file, and not the TEST-ONLY host-delta control); without it they are host code
    if (!strcmp(rt->m.arch, "qwen4exp")) can_device = can_s && gpu_there && model_qwen4_lora_device(&rt->m);
    const char *device = "metal";
#else
    if (rt->m.deepseek2 || rt->m.moe_gemma || rt->m.granite_hybrid || rt->m.nemotron_h || rt->m.lfm2)
        can_device = false;
    const char *device = "cuda";
#endif
    sb_lit(&r, ",\"device_kernels\":");
    if (can_device) sb_fmt(&r, "\"%s\"", device);
    else sb_lit(&r, "null");
    sb_fmt(&r, "},\"training\":{\"supported\":%s,\"reason\":",
           can_t ? "true" : "false");
    if (can_t) sb_lit(&r, "null");
    else { sb_lit(&r, "\""); sb_esc(&r, why_t, strlen(why_t)); sb_lit(&r, "\""); }
    sb_lit(&r, ",\"host\":\"cpu\"}}\n");
    if (r.failed) { free(r.s); cli_cleanup(NULL, NULL, &rt->tok, &rt->m); return 1; }
    fwrite(r.s, 1, r.n, stdout);
    free(r.s);
    cli_cleanup(NULL, NULL, &rt->tok, &rt->m);
    return 0;
}

// A refusal after the model loaded: release what the load took, then report.
// Three refusals in cli_load_model (the model's signature, the adapter's,
// the tokenizer) used to return with the model's runtime buffers
// still allocated; the process ends right after, so nothing grew, but every
// run of such a refusal under a leak sanitizer failed on it (R6.68.23, the
// whole suite's run under AddressSanitizer: 3.3 MB a process).
static bool cli_load_refused(cli_run *rt, int *rc) {
    cli_cleanup(NULL, NULL, &rt->tok, &rt->m);
    *rc = 1;
    return true;
}

// True when the process exits with *rc (a refusal, or one of the two modes).
static bool cli_load_model(cli_opts *o, cli_run *rt, const char *load_path, bool registry,
                           int tmpl_override, const oms_policy *signing, int *rc) {
    // training is the CPU path (v1), for both objectives: --train-dpo used to
    // load onto the GPU and then refuse with a message naming --train
    if (o->train_path || o->dpo_path) {
        o->mp.gpu_mode = GPU_OFF;
        o->mp.train = true;   // inkling2_loop: the reference route (its backward reads float32 matrices)
    }
    // --adapt-info answers for the model, not for where it happened to load:
    // training is CPU-hosted, and the device half is named separately
    if (o->adapt_info) o->mp.gpu_mode = GPU_OFF;
    if (o->serve) o->mp.n_seq = o->parallel;
    o->mp.lora_path = o->lora_path;
    // adapters that arrive after the load (--adapter with --serve), and --info adapter, which answers for the
    // load an adapter would get: a model whose cheapest form cannot carry one (deepseek2's absorbed MLA) loads
    // the form that can
    o->mp.lora_requests = o->n_adapters > 0 || o->adapt_info;
    o->mp.lora_sig = o->lora_sig;
    // Replay can replace the primary scale after CLI parsing.
    o->mp.lora_scale = o->lora_scale;
    o->mp.n_lora_extra = o->n_loras > 1 ? (o->n_loras - 1) : 0;
    for (int li = 0; li < o->mp.n_lora_extra; li++) {
        o->mp.lora_extra_paths[li] = o->lora_paths[li + 1];
        o->mp.lora_extra_scales[li] = o->lora_scales[li + 1];
    }
    if (!registry) {
        double t1 = now_s();
        // The signatures first (R6.68.79): they decide whether a file is read
        // as a model at all, so the loader sees no byte of one they refuse.
        // The load came first, and a file with no signature, or with other
        // bytes than the signed ones, went through the parser and the binders
        // on its way to the refusal.
        oms_result osr;
        if (!oms_check_model(load_path, signing, &osr)) { *rc = 1; return true; }
        if (osr.status[0])
            oms_result_json(&osr, rt->model_sig_json, sizeof rt->model_sig_json);
        // R1.2.3: an adapter changes what is served, so the same trusted key
        // and the same "required" apply to it, with its own bundle (including
        // post-parse single-adapter assignments from --train-resume / replay).
        int eff_n_loras = o->n_loras > 0 ? o->n_loras : (o->lora_path ? 1 : 0);
        const char *single_lpath = o->lora_path;
        float single_lscale = o->lora_scale;
        const char *const *eff_lpaths = o->n_loras > 1 ? o->lora_paths : &single_lpath;
        const float *eff_lscales = o->n_loras > 1 ? o->lora_scales : &single_lscale;
        oms_result asigs[MODEL_MAX_LORAS];
        memset(asigs, 0, sizeof asigs);
        if (eff_n_loras > 0) {
            for (int li = 0; li < eff_n_loras; li++) {
                oms_policy apol = { li == 0 ? o->lora_sig : NULL,
                                    o->model_pubkey, o->require_signed_model };
                if (!oms_check_artifact(eff_lpaths[li], &apol, "adapter", &asigs[li])) {
                    *rc = 1;
                    return true;
                }
            }
            if (asigs[0].status[0])
                oms_result_json(&asigs[0], rt->adapter_sig_json, sizeof rt->adapter_sig_json);
        }
        if (!model_load(&rt->m, load_path, &o->mp)) { *rc = 1; return true; }
        if (!tokenizer_init(&rt->tok, &rt->m.gf)) return cli_load_refused(rt, rc);
        // serve mode: the registry model's own pool is one thread by design
        // (slots create their pools), so the honest number here is the count
        // the slots divide, not the placeholder pool (the lab read "1 threads"
        // as a CPU fallback at one thread, 2026-09-23).
        // R19.17.1: a split set is named as the set, whichever part opened it, and says so; its split.count
        // decides, never the count of mapped files, which an --mtp-file companion adds to (a single file's line is
        // as it was)
        rt->set_parts = 1;
        if (!gguf_set_name(load_path, rt->set_path, sizeof rt->set_path, &rt->set_parts, NULL)) rt->set_parts = 1;
        char setnote[48] = "";
        if (rt->set_parts > 1) snprintf(setnote, sizeof setnote, " | a split set of %u parts", rt->set_parts);
        fprintf(stderr, "loaded %s | %s | %d layers | ctx %d | %d threads%s | %.2fs%s\n",
                cli_model_name(rt, load_path), rt->m.arch, model_layer_count(&rt->m), rt->m.n_ctx,
                o->serve ? o->n_threads
                         : rt->m.ink2 ? model_inkling2_threads(&rt->m)
                                      : tpool_size(rt->m.tp),
                o->serve ? " (divided across slots)" : "",
                now_s() - t1, setnote);
        if (rt->tok.n_repaired_ctrl_total > 0) {
            char rep_line[512];
            tok_format_repair_line(&rt->tok, rep_line, sizeof rep_line);
            if (rep_line[0]) fprintf(stderr, "%s\n", rep_line);
        }
        {   // R12.1b: a canonical build says which types it cannot run canonically
            char gaps[128];
            if (model_canon_gaps(&rt->m, gaps, sizeof gaps) && gaps[0])
                fprintf(stderr, "canon: %s have no canonical-order kernel in this build: their dot "
                        "products run the ISA-native order, so this model's bytes are not the "
                        "same on every ISA\n", gaps);
        }
        if (o->tool_info) {
            *rc = run_tool_info(o, rt, tmpl_override);
            return true;
        }
        if (o->adapt_info) {
            *rc = run_adapt_info(o, rt);
            return true;
        }
        // Measured-envelope sidecar, if one sits next to the model: the
        // load-time three-state gate. Certified/experimental print a banner and
        // load; an OUTSIDE-envelope verdict REFUSES the load with the measured
        // reason unless --force-uncertified is given. Silent when there is no
        // manifest.
        {
            // Resolve against the kernels this model actually loaded. A GPU
            // may be available while --gpu off (or a model-specific fallback)
            // leaves m.gpu NULL; classifying that CPU run as Metal/CUDA would
            // apply a verdict measured for a backend that did no work here.
#ifdef __APPLE__
            const char *env_backend = rt->m.gpu ? "metal" : "cpu";
#else
            const char *env_backend = rt->m.gpu ? "cuda" : "cpu";
#endif
            char env_line[256];
            int env_state = ENV_UNCLASSIFIED;
            bool ok = envelope_gate(load_path, RUNNER_VERSION, env_backend,
                                    o->force_uncertified, env_line,
                                    (int)sizeof env_line, &env_state);
            rt->env_state = env_state;
            rt->env_known = true;
            if (env_line[0]) fprintf(stderr, "%s\n", env_line);
            if (!ok) {
                cli_cleanup(NULL, NULL, &rt->tok, &rt->m);
                *rc = 1;
                return true;
            }
            // The server's /v1/runner/provenance reports the verdicts THIS
            // load ran under, so they are recorded here, where they were made.
            if (o->serve)
                provenance_note_load(&(provenance_load){
                    .model_path = load_path,
                    .signature = &osr,
                    .n_adapters = eff_n_loras,
                    .adapter_paths = eff_lpaths,
                    .adapter_scales = eff_lscales,
                    .adapter_signatures = asigs,
                    .envelope_state = env_state, .envelope_detail = env_line });
        }
        if (rt->m.mtp_layers)
            fprintf(stderr, "mtp: %d predictor block(s) declared, excluded from "
                    "the backbone; %s\n", rt->m.mtp_layers,
                    rt->m.mtp_ready ? (o->mtp_default ? "bound as the draft head (from the record)"
                                                      : "bound as the draft head (--mtp)")
                                : "not consumed (pass --mtp to draft from it)");
        if (rt->m.agent_profile)
            fprintf(stderr, "agent-profile: protocol=%u tokenizer=%u schema=%s digest=%s features=%llu\n",
                    rt->m.agent_protocol_version, rt->m.agent_tokenizer_version,
                    rt->m.agent_schema_id, rt->m.agent_schema_digest,
                    (unsigned long long)rt->m.n_agent_required_features);
        char ident[256];
        sampler_ident(gguf_get_str(&rt->m.gf, "general.name", NULL), rt->m.path,
                      ident, sizeof(ident));
        int preset_tmpl = tmpl_override >= 0 ? tmpl_override
                        : template_detect(gguf_get_str(&rt->m.gf,
                                          "tokenizer.chat_template", NULL), NULL);
        sampler_file sfile;
        model_sampling_file(&rt->m.gf, &sfile);
        const sampler_preset *sp = sampler_resolve_file(&o->smp, rt->m.arch, ident,
                                                        preset_tmpl, &sfile, &o->ov);
        char sdesc[256];
        sampler_describe(&o->smp, sp, sdesc, sizeof(sdesc));
        fprintf(stderr, "sampling: %s\n", sdesc);
        {
            char fdesc[160];
            sampler_file_describe(&sfile, fdesc, sizeof fdesc);
            if (fdesc[0]) fprintf(stderr, "sampling: %s\n", fdesc);
        }
        snprintf(rt->sampling, sizeof rt->sampling, "%s", sdesc);
        rt->load_s = now_s() - t1;
        // An operator who set a reasoning-channel default must see it here:
        // the line above describes the sampler for calls and answers, and
        // silence about the reasoning turn reads as "there is only one".
        if (o->reasoning_temp >= 0.0f)
            fprintf(stderr, "reasoning: temp %.2f (top_p, min_p, top_k "
                            "inherited from the request or the preset)\n",
                    (double)o->reasoning_temp);
    } else {
        // swap mode: no model yet, so the preset is chosen per model at load
        sampler_resolve(&o->smp, NULL, NULL, -1, &o->ov);
    }
    return false;
}

// --serve: hand the loaded model (or, for a swap set, none) to the server,
// with the watermark key and the per-request adapters it serves.
static int run_serve(cli_opts *o, cli_run *rt, const wm_key *wmk, bool wm_on,
                     bool registry, int tmpl_override, const oms_policy *signing) {
    if (wm_on) server_set_watermark(wmk);
    server_set_draft_off(o->draft_off);
    server_set_vision(rt->m.vision);
    if (o->n_adapters) server_set_adapters(o->adapter_names, o->adapter_paths,
                                        o->n_adapters, o->lora_scale);
    int rc = server_run(registry ? NULL : &rt->m, registry ? NULL : &rt->tok,
                        o->model_path, &o->mp, o->smp, &o->ov, o->port, o->parallel, o->n_threads,
                        o->ttl, o->draft_path, o->draft_k, o->draft_lookup,
                        o->reasoning_budget, o->reasoning_budget_message,
                        o->reasoning_temp, o->loop_guard, o->ignore_eos,
                        tmpl_override, o->force_uncertified, signing);
    return rc;
}

// The engine over the loaded model: the watermark hook, a draft model, the
// MTP head or the lookup draft, a --json-schema constraint, and the prompt
// token buffer. False when one of them is refused or cannot be had.
static bool cli_engine_setup(cli_opts *o, cli_run *rt, bool wm_on, wm_state *cli_wm) {
    if (!engine_init(&rt->e, &rt->m, &rt->tok, &o->smp)) { // rt->e zeroed with rt_state
        fprintf(stderr, "error: out of memory initializing engine\n");
        return false;
    }
    rt->e.ignore_eos = o->ignore_eos;
    rt->e.json_mode = o->json_mode;
    rt->e.progress = true;
    if (wm_on) {
        rt->e.wm_prepare = wm_prepare;
        rt->e.wm_ud = cli_wm;
    }
    if (o->draft_path) {
        rt->e.dm = spec_draft_load(o->draft_path, &rt->m, &o->mp);
        if (rt->e.dm) {
            rt->e.draft_k = o->draft_k;
            fprintf(stderr, "draft: %s (%d tokens per round)\n", o->draft_path,
                    engine_draft_k(&rt->e));
        } else if (o->draft_required) {
            fprintf(stderr, "error: --draft-required: %s was refused above and"
                            " the run would have decoded without it\n",
                    o->draft_path);
            return false;
        }
    }
    // Receipts & replay honesty: non-deterministic async io_uring timing on Kimi is UNVERIFIABLE
    if (rt->m.kimi && model_kimi_async_unverifiable(&rt->m) &&
        (o->transcript_path || o->receipts_dir || o->record_path)) {
        fprintf(stderr, "error: --record is refused when RUNNER_KIMI_ASYNC_IO=1 makes Kimi "
                        "cold-expert substitution timing non-deterministic (UNVERIFIABLE)\n");
        return false;
    }
    // Auto-enable embedded Kimi-K3.1-Pro-DSpark 7-token parallel drafter unless explicitly suppressed
    if (rt->m.kimi && model_kimi_mtp_ready(&rt->m) &&
        !o->verify_path && !o->mtp_on && !o->draft_off && !o->mp.no_mtp &&
        !o->draft_path && !o->draft_lookup && !o->train_path && !o->dpo_path &&
        !o->replay_train && !o->score && !o->session_out && !o->resume_path && !o->suspend_after) {
        o->mtp_on = true;
        o->mtp_default = true;
    }
    // a --verify replay binds its record's source (R3.39.4); where this
    // route cannot draft from it, the replay decodes plain, which emits the
    // same tokens, and the route check then names the difference
    if (o->verify_path && o->mtp_on && !model_mtp_ready(&rt->m)) {
        fprintf(stderr, "verify: the record drafted from the NextN head, which this "
                        "route cannot; the replay decodes plain\n");
        o->mtp_on = false;
    }
    if (o->verify_path && o->draft_lookup && !model_spec_verify_ok(&rt->m)) {
        fprintf(stderr, "verify: the record drafted from the context lookup, which "
                        "this route cannot; the replay decodes plain\n");
        o->draft_lookup = false;
    }
    if (o->mtp_on) {
        if (!model_mtp_ready(&rt->m)) {
            if (rt->m.ink2)
                fprintf(stderr, "error: --mtp is not supported on inkling2_loop models\n");
            else
                fprintf(stderr, "error: --mtp: the head is bound but drafts need "
                                "the CPU path (rerun with --gpu off)\n");
            return false;
        }
        rt->e.mtp_on = true;
        rt->e.draft_k = o->draft_k;
        rt->e.draft_default = o->mtp_default;
        fprintf(stderr, "mtp: drafting from the model's NextN head "
                "(%d tokens per round)%s\n", engine_draft_k(&rt->e),
                o->mtp_default ? "; the record's default source (JSON output)" : "");
    }
    if (o->draft_lookup) {
        if (rt->m.ink2 || !model_spec_verify_ok(&rt->m)) {
            if (rt->m.ink2)
                fprintf(stderr, "error: --draft-lookup is not supported on inkling2_loop models\n");
            else
                fprintf(stderr, "error: --draft-lookup: the verify walk needs "
                                "host-readable hidden work (rerun with --gpu off)\n");
            return false;
        }
        rt->e.lookup_on = true;
        rt->e.draft_k = o->draft_k;
        rt->e.draft_default = o->lookup_default;
        fprintf(stderr, "lookup: drafting from the context (n-grams of %d..%d "
                "tokens, up to %d per round)%s\n", ENGINE_LOOKUP_N_MIN,
                ENGINE_LOOKUP_N_MAX, engine_draft_k(&rt->e),
                o->lookup_default ? "; the record's default source (draft_hints)" : "");
    }
    engine_note_draft_route(&rt->e);
    if (o->schema_file) {
        size_t ssz = 0;
        char *schema_text = plat_read_file(o->schema_file, MAX_INPUT_FILE, &ssz);
        if (!schema_text) { fprintf(stderr, "error: cannot read %s\n", o->schema_file); return false; }
        struct jv *sj = json_parse(schema_text, ssz);
        free(schema_text);
        if (!sj) { fprintf(stderr, "error: %s is not valid JSON\n", o->schema_file); return false; }
        char serr[320];   // a pattern's refusal names its construct (R2.18)
        // compiled for this one run and freed with it: its pattern caches
        // belong to this thread (see completion.c's compile site)
        rt->e.schema = schema_compile(sj, serr, sizeof(serr));
        jv_free(sj);
        if (!rt->e.schema) { fprintf(stderr, "error: unsupported schema: %s\n", serr); return false; }
        sval_init(&rt->e.sv, rt->e.schema);
    }

    rt->tok_cap = (o->prompt ? strlen(o->prompt) : 0) + (size_t)rt->m.n_ctx + 32;
    // tok_encode narrows the capacity to int, so keep it representable
    if (rt->tok_cap > INT_MAX) rt->tok_cap = INT_MAX;
    rt->toks = malloc(sizeof(int32_t) * rt->tok_cap);
    if (!rt->toks) { fprintf(stderr, "error: out of memory\n"); return false; }
    return true;
}

// TRAIN_ADAM_* constants live in train_record.h so replay and training share them.
#define TRAIN_STR_(x) #x
#define TRAIN_STR(x)  TRAIN_STR_(x)

static bool train_adam_step(cli_opts *o, cli_run *rt, int step, double lr) {
    if (model_full_on(&rt->m)) {
        if (model_full_adam_step(&rt->m, (float)lr, (float)TRAIN_ADAM_BETA1,
                                 (float)TRAIN_ADAM_BETA2, (float)TRAIN_ADAM_EPS,
                                 o->weight_decay, step))
            return true;
        fprintf(stderr, "error: cannot allocate optimizer state\n");
        return false;
    }
    if (model_lora_adam_step(&rt->m, (float)lr, (float)TRAIN_ADAM_BETA1,
                             (float)TRAIN_ADAM_BETA2, (float)TRAIN_ADAM_EPS,
                             o->weight_decay, step))
        return true;
    fprintf(stderr, "error: cannot allocate optimizer state\n");
    return false;
}

// What a run trains: the attached adapter, or a fresh one; refused on a
// device-resident model.
// R8.25.2 --train-full: every dense projection of an F32 file, into a variant
static bool train_full_prepare(cli_opts *o, cli_run *rt) {
    const char *no = o->train_gpu ? "--train-gpu" : o->dpo_path ? "--train-dpo"
                   : o->train_teacher ? "--train-teacher" : o->save_every > 0 ? "--save-every"
                   : o->train_resume ? "--train-resume" : o->kill_at ? "a kill rule"
                   : o->n_eval ? "--train-eval" : o->stop_file ? "a stop file"
                   : o->train_lp_path ? "--train-logprobs" : NULL;
    if (no) {
        fprintf(stderr, "error: --train-full does not take %s yet\n", no);
        return false;
    }
    char why[512] = "";
    if (!model_full_train_init(&rt->m, why, sizeof why)) {
        fprintf(stderr, "error: --train-full: %s\n", why);
        return false;
    }
    uint64_t params = 0;
    int n = model_full_count(&rt->m, &params);
    fprintf(stderr, "train: full weights, %d projection matrices (%llu parameters), f32 masters "
            "from the model file\n", n, (unsigned long long)params);
    return true;
}

static const char train_inkling_cpu_reason[] =
    "inkling2_loop uses the serial float32 CPU reference route for training";

static bool train_prepare(cli_opts *o, cli_run *rt) {
    // nemochonk trains its adapters on its CPU route (model_nemochonk_lora_backward), cross-entropy only; on Metal
    // --train-gpu runs the step's weight products on the device in the CPU's order. The rest is refused here, before
    // any step
    if (rt->m.nemochonk) {
        const char *refusal = NULL;
#ifndef RUNNER_GPU_METAL
        const char *tg = getenv("RUNNER_TRAIN_GPU");
        if (tg && *tg && strcmp(tg, "0"))
            refusal = "requires Metal for --train-gpu";
        else if (o->train_gpu && !rt->m.vision)
            refusal = "requires Metal for --train-gpu";
        else if (o->train_gpu && !rt->m.vision->gpu)
            refusal = "requires a usable GPU for --train-gpu vision products";
        else
#endif
        if (o->train_full)
            refusal = "trains adapters only (omit --train-full)";
        else if (o->train_teacher || o->dpo_path)
            refusal = "supports cross-entropy only (omit --train-teacher and --train-dpo)";
        if (refusal) {
            fprintf(stderr, "error: nemochonk LoRA training %s\n", refusal);
            return false;
        }
    }
    if (rt->m.kimi) {
        const char *refusal = NULL;
        const char *tg = getenv("RUNNER_TRAIN_GPU");
        if (o->train_gpu || (tg && *tg && strcmp(tg, "0")))
            refusal = "runs on the CPU route (omit --train-gpu and RUNNER_TRAIN_GPU)";
        else if (o->train_full)
            refusal = "trains adapters only (omit --train-full)";
        else if (o->train_teacher || o->dpo_path)
            refusal = "supports cross-entropy only (omit --train-teacher and --train-dpo)";
        if (refusal) {
            fprintf(stderr, "error: kimi LoRA training %s\n", refusal);
            return false;
        }
    }
    if (!strcmp(rt->m.arch, "qwen4exp")) {
        const char *tg = getenv("RUNNER_TRAIN_GPU");
        const char *refusal = NULL;
#ifdef RUNNER_GPU_METAL
        // The inference backend stays off. Only --train-gpu starts the Metal training context.
        if (o->gpu_requested)
            refusal = "requires a CPU-only model load (use --gpu off with --train-gpu)";
        else if (!o->train_gpu && tg && *tg && strcmp(tg, "0"))
            refusal = "cannot use the CUDA assist on Metal (unset RUNNER_TRAIN_GPU and use --train-gpu)";
#else
        if (o->gpu_requested || (tg && *tg && strcmp(tg, "0")))
            refusal = "is CPU-only (use --gpu off without --train-gpu or RUNNER_TRAIN_GPU)";
        else if (o->train_gpu && !rt->m.vision)
            refusal = "is CPU-only (use --gpu off without --train-gpu or RUNNER_TRAIN_GPU)";
        else if (o->train_gpu && !rt->m.vision->gpu)
            refusal = "requires a usable GPU for --train-gpu vision products";
#endif
        else if (o->mtp_on || rt->m.mtp_ready)
            refusal = "does not use MTP (omit --mtp and --mtp-file)";
        else if (o->train_full)
            refusal = "does not support full-weight updates (omit --train-full)";
        else if (o->train_teacher || o->dpo_path)
            refusal = "supports cross-entropy only (omit --train-teacher and --train-dpo)";
        if (refusal) {
            fprintf(stderr, "error: Qwen4 LoRA training %s\n", refusal);
            return false;
        }
        refusal = qwen4_train_kv_refusal(&o->mp);
        if (refusal) {
            fprintf(stderr, "error: %s\n", refusal);
            return false;
        }
        char why[256];
        if (!model_lora_train_supported(&rt->m, why, sizeof why)) {
            fprintf(stderr, "error: %s\n", why);
            return false;
        }
        int window = o->train_ctx < rt->m.n_ctx ? o->train_ctx : rt->m.n_ctx;
        if (window < 2) {
            fprintf(stderr, "error: Qwen4 LoRA training needs a context of at least two tokens\n");
            return false;
        }
        model_train_workspace training;
        if (!model_qwen4_train_workspace(&rt->m, window, rt->m.n_batch, o->lora_rank, &training)) {
            fprintf(stderr, "error: Qwen4 LoRA workspace exceeds addressable memory; reduce --train-ctx\n");
            return false;
        }
        plat_capacity capacity;
        plat_capacity_get(&capacity);
        uint64_t available = capacity.ram_available_bytes;
        if ((available || capacity.memory_max_bytes) && training.total > available) {
            fprintf(stderr, "error: Qwen4 LoRA workspace %llu bytes exceeds available RAM %llu bytes; "
                    "reduce --train-ctx\n", (unsigned long long)training.total, (unsigned long long)available);
            return false;
        }
        fprintf(stderr, "train: Qwen4 LoRA workspace %llu bytes at %d tokens\n",
                (unsigned long long)training.total, training.window);
    }
    if (rt->m.ink2 && o->train_teacher) {
        fprintf(stderr, "error: teacher distillation (KD) does not cover inkling2_loop yet\n");
        return false;
    }
    if (rt->m.ink2 && o->dpo_path) {
        fprintf(stderr, "error: DPO training does not cover inkling2_loop yet\n");
        return false;
    }
    // Metal offloads the weight products. Attention still uses the host KV rows.
    // CUDA keeps the --train-kv-f32 restriction. With --kv f32 and --gpu off,
    // only the attention backward needs to stay on the host for the cache type.
    if (o->train_kv_f32) {
#ifndef RUNNER_GPU_METAL
        if (o->train_gpu) {
            fprintf(stderr, "error: --train-kv-f32 keeps an f32 KV cache on the CPU path only "
                    "with this backend. Run without --train-gpu.\n");
            return false;
        }
#endif
        // Check the requested format too. Unsupported head widths can
        // discard a compressed cache before the model reports its format.
        if (rt->m.gpu || !rt->m.kv_f32 || o->mp.kv_q8 || o->mp.kv_split || o->mp.kv_fp4) {
            fprintf(stderr, "error: --train-kv-f32 keeps an f32 KV cache on the host. "
                    "Use --gpu off and omit --kv q8, k8v4 or fp4.\n");
            return false;
        }
    }
    if (rt->m.vision) {
        const char *vbad = o->train_full ? "--train-full (multimodal training writes LoRA adapters only)"
                         : o->dpo_path ? "--train-dpo (multimodal training supports cross-entropy only)"
                         : o->train_teacher ? "--train-teacher (multimodal training supports cross-entropy only)"
                         : NULL;
        if (vbad) {
            fprintf(stderr, "error: --mmproj multimodal training does not take %s\n", vbad);
            return false;
        }
    }
    if (o->train_full && !rt->m.gpu) return train_full_prepare(o, rt);
    if (rt->m.gpu) {
        // v1 trains on the CPU path only (D8 is CUDA training); refuse
        // loudly rather than train a model whose forward the backward
        // cannot see.
        fprintf(stderr, "error: training is CPU-only for now; run with "
                "--gpu off\n");
        return false;
    }
    bool fresh_lora = !rt->m.lora;
    if (fresh_lora) {
        uint64_t iseed = o->seed_given ? o->seed : 0;
        if (!model_lora_train_init(&rt->m, o->lora_rank,
                                   2.0f * (float)o->lora_rank, iseed))
            return false;
        fprintf(stderr, "train: fresh rank-%d adapters on every %sprojection (alpha %g)\n",
                o->lora_rank, rt->m.hyper_conn ? "mixer " : "",
                (double)(2.0f * o->lora_rank));
    }
    if (rt->m.vision) {
        const char *vms = o->vision_lora_mode ? o->vision_lora_mode : "all";
        runner_vision_lora_mode vmode = !strcmp(vms, "off") ? RUNNER_VIS_LORA_OFF
                                      : !strcmp(vms, "projector") ? RUNNER_VIS_LORA_PROJECTOR
                                      : RUNNER_VIS_LORA_ALL;
        uint64_t iseed = o->seed_given ? o->seed : 0;
        int r = fresh_lora ? o->lora_rank : model_lora_rank(&rt->m);
        if (r <= 0) r = o->lora_rank;
        float eff_alpha = (!fresh_lora && rt->m.lora_alpha > 0.0f) ? rt->m.lora_alpha : 2.0f * (float)r;
        float eff_scale = fresh_lora ? 1.0f : o->lora_scale;
        int vis_nad = 0;
        uint64_t vis_npar = 0;
        char verr[256] = "";
        if (!runner_vision_lora_train_configure(rt->m.vision, vmode, o->train_resume != NULL,
                                                r, eff_alpha, eff_scale,
                                                iseed ^ 0x5649534c4f524131ULL,
                                                &vis_nad, &vis_npar, verr, sizeof verr)) {
            fprintf(stderr, "error: %s\n", verr[0] ? verr : "failed to configure vision LoRA adapters");
            return false;
        }
        if (!o->train_resume && vis_nad > 0)
            fprintf(stderr, "train: %s rank-%d vision adapters on %d %s projection%s (%llu parameters)\n",
                    fresh_lora ? "fresh" : "active", r, vis_nad,
                    vmode == RUNNER_VIS_LORA_PROJECTOR ? "projector" : "ViT + projector",
                    vis_nad == 1 ? "" : "s", (unsigned long long)vis_npar);
        if (!runner_vision_lora_grad_alloc(rt->m.vision)) {
            fprintf(stderr, "error: out of memory allocating vision LoRA gradients\n");
            return false;
        }
        if (o->train_gpu && rt->m.vision->gpu && rt->m.vision->lora)
            rt->m.vision->lora->train_gpu = true;
    }
    // Inkling's reference engine: on Metal, --train-gpu runs its float32 matrices' products on the device in the
    // CPU route's exact arithmetic (model_inkling2_train_gpu), as any model's --train-gpu: asked for by name, so no
    // device is an error, and a budget that holds part of the matrices leaves the rest on the CPU. Elsewhere it has
    // no training device path. Without --train-gpu nothing changes.
    if (rt->m.ink2) {
        if (!o->train_gpu) return true;
#ifdef RUNNER_GPU_METAL
        rt->m.train_gpu_budget = o->train_gpu_budget;
        if (!gpu_train_init(&rt->m)) {
            if (rt->m.train_gpu_err != 2)
                fprintf(stderr, "error: --train-gpu needs a usable Metal GPU (macOS 15 or later); none is usable "
                        "here\n");
            return false;
        }
        rt->m.train_dev = true;
        return model_inkling2_train_gpu(&rt->m);
#else
        if (rt->m.vision) {
            if (!rt->m.vision->gpu) {
                fprintf(stderr, "error: --train-gpu needs a usable GPU; none is usable here\n");
                return false;
            }
            fprintf(stderr, "train-gpu: inkling2_loop text trunk runs on CPU; offloading vision encoder products to %s\n",
                    FIT_GPU_BACKEND);
            return true;
        }
        fprintf(stderr, "train-gpu: %s; --train-gpu has no effect\n", train_inkling_cpu_reason);
        return true;
#endif
    }
#ifndef RUNNER_GPU_METAL
    if (o->train_gpu && rt->m.vision && (rt->m.nemochonk || !strcmp(rt->m.arch, "qwen4exp"))) {
        fprintf(stderr, "train-gpu: %s text trunk runs on CPU; offloading vision encoder products to %s\n",
                rt->m.arch, FIT_GPU_BACKEND);
        return true;
    }
#endif
    // R8.19 --train-gpu: the weight products of a step (the forward, the
    // heads, the recompute, the transposed products) on the device. Asked
    // for by name, so no device is an error, not a quiet CPU run.
    if (o->train_gpu) {
#ifndef RUNNER_GPU_METAL
        // OLMo's gradient check requires f32 KV rows. Metal can run the
        // device products in that check with attention on the host.
        if (rt->m.ad && rt->m.ad->id == ARCH_OLMO2) {
            fprintf(stderr, "error: --train-gpu: olmo2's backward runs on the CPU only: its gradient gate needs "
                    "f32 KV rows, which the GPU trainer does not keep yet; train without --train-gpu\n");
            return false;
        }
#endif
        rt->m.train_gpu_budget = o->train_gpu_budget;
        if (!gpu_train_init(&rt->m)) {
            // a budget the device cannot give has said so itself
            if (rt->m.train_gpu_err != 2)
#ifdef RUNNER_GPU_METAL
                fprintf(stderr, "error: --train-gpu needs a usable Metal GPU (macOS 15 or "
                        "later); none is usable here\n");
#else
                fprintf(stderr, "error: --train-gpu needs a CUDA build and an "
                        "NVIDIA GPU; none is usable here\n");
#endif
            return false;
        }
        rt->m.train_dev = true;
#ifndef RUNNER_GPU_METAL
        model_train_pin_scratch(&rt->m);   // R8.24.1: faster copies only
#endif   // Metal: the host's memory is the device's (unified), nothing to pin
        return true;
    }
    // D8 slice 2, opt-in: run the backward's transposed matvec on the
    // device with the weights cached there. The kernel is gated
    // bit-identical to the CPU chain, so the adapter bytes do not
    // depend on this switch — only the step time does. Failing to init
    // (no CUDA) just stays on the CPU without a word beyond this one.
    {
        const char *tg = getenv("RUNNER_TRAIN_GPU");
#ifdef RUNNER_GPU_METAL
        // The assist's adapter is the CPU's byte for byte because its CUDA
        // kernel is the CPU chain's; no Metal kernel is held to that chain, so
        // a Metal build keeps the assist's product on the CPU (--train-gpu
        // runs the products on Metal, within tolerance)
        if (tg && *tg && strcmp(tg, "0") != 0)
            fprintf(stderr, "train-gpu: no usable CUDA device for RUNNER_TRAIN_GPU's byte-exact "
                    "product (no Metal kernel is held to the CPU's chain; --train-gpu runs the "
                    "products on Metal within tolerance) — training on the CPU\n");
#else
        if (tg && *tg && strcmp(tg, "0") != 0 && !gpu_train_init(&rt->m))
            fprintf(stderr, "train-gpu: no usable CUDA device — "
                    "training on the CPU\n");
#endif
    }
    return true;
}

// --train-dpo's steps: one preference pair per step, cycled in file order.
static bool train_dpo_steps(cli_opts *o, cli_run *rt, dpo_pair *pairs,
                            int n_pair, int wctx, double *first_loss,
                            double *last_loss) {
    if (rt->m.ink2) {
        fprintf(stderr, "error: DPO training does not cover inkling2_loop yet\n");
        return false;
    }
    // DPO (arXiv 2305.18290 eq. 7). pi_ref is this model with the adapter
    // bypassed, so it costs no second copy of the weights; src/dpo.c shows why no
    // new kernel is needed. tests/test_dpo_grad.c gates loss and gradient against
    // an independent reference: a loss that merely descends proves nothing.
    fprintf(stderr, "train-dpo: %d pair%s, %d steps, lr %g, beta %g, ctx %d\n",
            n_pair, n_pair == 1 ? "" : "s", o->train_steps, (double)o->train_lr,
            (double)o->dpo_beta, wctx);
    double acc_sum = 0, margin_sum = 0;
    for (int step = 1; step <= o->train_steps; step++) {
        dpo_pair *q = &pairs[(step - 1) % n_pair];
        double step_t0 = plat_now();
        dpo_step d;
        if (!dpo_accumulate(&rt->m, (double)o->dpo_beta, q->tw, q->nw, q->mw,
                            q->tl, q->nl, q->ml, &d)) {
            fprintf(stderr, "error: DPO step failed\n");
            return false;
        }
        // the --train step's rule (R6.68.115): a step whose numbers or
        // gradient are not finite stops the run before the optimizer
        // touches the adapter. A finite loss alone does not show it: an
        // infinite margin scores 0, its log-probabilities infinite.
        double gmax = 0, gmean = 0;
        if (!fp_finite_f64(d.loss) || !fp_finite_f64(d.margin) || !fp_finite_f64(d.coeff) ||
            !fp_finite_f64(d.logp_w) || !fp_finite_f64(d.logp_l) ||
            !fp_finite_f64(d.logp_ref_w) || !fp_finite_f64(d.logp_ref_l) ||
            !model_lora_grad_norms(&rt->m, &gmax, &gmean)) {
            fprintf(stderr, "error: DPO step %d: the loss, a log-probability or a "
                    "gradient is not finite; the adapter stays as step %d left it\n",
                    step, step - 1);
            return false;
        }
        if (!train_adam_step(o, rt, step, o->train_lr)) return false;
        if (step == 1) *first_loss = d.loss;
        *last_loss = d.loss;
        acc_sum += d.acc;
        margin_sum += d.margin;
        double step_s = plat_now() - step_t0;
        // margin and acc are the fields that say whether the objective
        // is doing anything: a run whose loss falls while the margin
        // stays at zero has learned to shrink the reference gap rather
        // than to prefer the chosen completion.
        if (!o->replay_train) {
            printf("{\"step\":%d,\"pair\":%d,\"tokens\":%d,"
                   "\"loss\":%.6f,\"margin\":%.6f,\"acc\":%.0f,"
                   "\"coeff\":%.6g,\"logp_w\":%.4f,\"logp_l\":%.4f,"
                   "\"logp_ref_w\":%.4f,\"logp_ref_l\":%.4f,"
                   "\"step_s\":%.2f}\n",
                   step, (step - 1) % n_pair, q->nw + q->nl,
                   d.loss, d.margin, d.acc, d.coeff,
                   d.logp_w, d.logp_l, d.logp_ref_w, d.logp_ref_l, step_s);
            fflush(stdout);
        }
        if (o->save_every > 0 && step % o->save_every == 0 &&
            !model_lora_save(&rt->m, o->train_out))
            return false;
    }
    fprintf(stderr, "train-dpo: mean margin %.6f, accuracy %.3f over "
            "%d steps\n", margin_sum / o->train_steps,
            acc_sum / o->train_steps, o->train_steps);
    return true;
}

// Before the first step: warnings (never a refusal) for the settings that make
// an adapter memorize its data and give the memorized answer to unrelated
// prompts; the study and its numbers are in docs/lora.md. The documented use
// (hundreds of examples, one to three passes) prints nothing.
#define TRAIN_LR_DEFAULT 1e-4f

static uint64_t train_tokens_hash(const int32_t *t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        h ^= (uint32_t)t[i];
        h *= 1099511628211ull;
    }
    return h;
}

static int u64_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static void train_risk_warn(const cli_opts *o, const train_ex *exs, int n_ex, int eot_id) {
    if (n_ex < 1) return;
    double passes = (double)o->train_steps / n_ex;
    if (passes > 3.0 && n_ex < 200)
        fprintf(stderr, "train: warning: %d steps over %d example%s is %.1f passes over "
                "the data (one example per step). With this little data an adapter "
                "memorizes its completions and starts giving them to unrelated prompts; "
                "1 to 3 passes, more examples, or examples where other questions keep "
                "their usual answers avoid it\n", o->train_steps, n_ex,
                n_ex == 1 ? "" : "s", passes);
    // prompt/completion data: the completion is the run of tokens after the
    // first scored transition
    if (exs[0].w) {
        uint64_t *h = malloc(sizeof(*h) * (size_t)n_ex);
        int n_h = 0, short_open = 0, with_eot = 0;
        for (int i = 0; h && i < n_ex; i++) {
            const train_ex *e = &exs[i];
            int c0 = -1;
            for (int k = 0; k < e->n - 1; k++)
                if (e->w[k] != 0.0f) { c0 = k + 1; break; }
            if (c0 < 0) continue;
            h[n_h++] = train_tokens_hash(e->t + c0, e->n - c0);
            if (eot_id >= 0 && e->t[e->n - 1] == eot_id) with_eot++;
            else if (e->n - c0 < 32) short_open++;
        }
        if (h && n_h >= 2) {
            qsort(h, (size_t)n_h, sizeof(*h), u64_cmp);
            int best = 1, run = 1;
            for (int i = 1; i < n_h; i++) {
                run = h[i] == h[i - 1] ? run + 1 : 1;
                if (run > best) best = run;
            }
            if (2 * best > n_h)
                fprintf(stderr, "train: warning: %d of %d completions are the same text, "
                        "so the data teaches that every prompt of this shape gets that "
                        "answer, and the adapter will give it to unrelated prompts too; "
                        "add examples where other questions get their usual answers\n",
                        best, n_h);
        }
        if (with_eot == 0 && short_open * 2 > n_h && n_h > 0)
            fprintf(stderr, "train: warning: the completions do not end with an "
                    "end-of-turn token, so after the trained answer the model keeps "
                    "generating (it tends to repeat the answer); --train-eot, or "
                    "\"end_of_turn\": true on a line, teaches it to stop\n");
        free(h);
    }
    if (o->train_lr > 2.0f * TRAIN_LR_DEFAULT)
        fprintf(stderr, "train: warning: --lr %g is %.0fx the default %g, and the "
                "adapter's scale is alpha/rank = 2; on small data that memorizes "
                "within a few passes\n", (double)o->train_lr,
                (double)(o->train_lr / TRAIN_LR_DEFAULT), (double)TRAIN_LR_DEFAULT);
}

// --train-logprobs: the forward a step trains through, observed position by
// position (model_t.tape_logits_cb). Position t's logits give the logprob of
// token t+1 through engine_logsumexp, the normalizer every logprob the runner
// reports divides by, so a line compares bit for bit with what a sampler
// reported for the same tokens under the same weights.
typedef struct { const train_ex *ex; float *lp; int V; } train_lp_obs;

static void train_lp_observe(void *ud, int t, const float *lg) {
    train_lp_obs *ob = ud;
    int k = t + 1 - ob->ex->first;
    if (k < 0 || t + 1 >= ob->ex->n) return;
    ob->lp[k] = lg[ob->ex->t[t + 1]] - engine_logsumexp(lg, ob->V);
}

static bool train_lp_write(FILE *f, int step, int example, const train_ex *ex,
                           const float *lp) {
    fprintf(f, "{\"step\":%d,\"example\":%d,\"first\":%d,\"logprobs\":[",
            step, example, ex->first);
    // written before the step's finiteness check stops a non-finite run, so a
    // number here can be NaN: null, and the line still parses
    char nb[32];
    for (int k = 0; k < ex->n - ex->first; k++)
        fprintf(f, "%s%s", k ? "," : "", json_numg(nb, 9, lp[k]));
    return fprintf(f, "]}\n") > 0;
}

// --train-teacher (R8.15): the teacher's .npy pair as a distillation pipeline
// writes it (topk_idx.npy int32 and topk_logp.npy float32, both [lines,
// positions, k]; scripts/kd-teacher.py writes it from a parent GGUF). Row n
// is line n of the --train file; position p is the teacher's distribution
// for completion token p, which transition first-1+p scores. Read a line at
// a time, per step: a corpus of 2,000 lines of 512 positions at top-64 is
// half a gigabyte.
typedef struct {
    char *idx_path, *logp_path;
    FILE *fi, *fl;
    int64_t off_i, off_l;
    int n, p, k;
} train_teacher;

static void train_teacher_close(train_teacher *tt) {
    if (tt->fi) fclose(tt->fi);
    if (tt->fl) fclose(tt->fl);
    free(tt->idx_path);
    free(tt->logp_path);
    memset(tt, 0, sizeof *tt);
}

static char *train_teacher_path(const char *dir, const char *name) {
    size_t n = strlen(dir) + strlen(name) + 2;
    char *p = malloc(n);
    if (p) snprintf(p, n, "%s/%s", dir, name);
    return p;
}

// Read line `ex_i`'s first `nc` positions into transition-aligned rows: ids
// and logp hold (n - 1) * k entries, rows before the completion zeroed (the
// prompt's weights mask them).
static bool train_teacher_rows(train_teacher *tt, int ex_i, const train_ex *ex,
                               int32_t *ids, float *logp) {
    int nc = ex->n - ex->first;
    size_t k = (size_t)tt->k, skip = (size_t)(ex->first - 1) * k;
    memset(ids, 0, sizeof *ids * skip);
    memset(logp, 0, sizeof *logp * skip);
    int64_t row = (int64_t)ex_i * tt->p * tt->k * 4;
    return npy_seek(tt->fi, tt->off_i + row) && npy_seek(tt->fl, tt->off_l + row) &&
           fread(ids + skip, sizeof *ids * k, (size_t)nc, tt->fi) == (size_t)nc &&
           fread(logp + skip, sizeof *logp * k, (size_t)nc, tt->fl) == (size_t)nc;
}

// Open and check the pair against the examples and the model, then read every
// row the run will use once: ids inside the vocabulary, distinct within a row
// and not a token the model suppresses (its probability is zero by
// construction), log-probabilities finite with a sum of probabilities no
// more than one past rounding. A bad row is refused here, before the first
// step, rather than at the step that reaches it.
static bool train_teacher_open(const char *dir, const model_t *m,
                               const train_ex *exs, int n_ex, train_teacher *tt) {
    memset(tt, 0, sizeof *tt);
    tt->idx_path = train_teacher_path(dir, "topk_idx.npy");
    tt->logp_path = train_teacher_path(dir, "topk_logp.npy");
    if (!tt->idx_path || !tt->logp_path) {
        fprintf(stderr, "error: out of memory opening --train-teacher\n");
        return false;
    }
    char why[128] = "";
    npy_header hi, hl;
    tt->fi = plat_fopen(tt->idx_path, "rb");
    tt->fl = plat_fopen(tt->logp_path, "rb");
    if (!tt->fi || !tt->fl) {
        fprintf(stderr, "error: --train-teacher: cannot open %s\n",
                tt->fi ? tt->logp_path : tt->idx_path);
        return false;
    }
    if (!npy_read_header(tt->fi, &hi, why, sizeof why)) {
        fprintf(stderr, "error: --train-teacher: %s: %s\n", tt->idx_path, why);
        return false;
    }
    if (!npy_read_header(tt->fl, &hl, why, sizeof why)) {
        fprintf(stderr, "error: --train-teacher: %s: %s\n", tt->logp_path, why);
        return false;
    }
    if (strcmp(hi.descr, "<i4") != 0 || strcmp(hl.descr, "<f4") != 0 ||
        hi.fortran_order || hl.fortran_order) {
        fprintf(stderr, "error: --train-teacher: topk_idx.npy must be <i4 and "
                "topk_logp.npy <f4, both in C order (got %s and %s)\n",
                hi.descr, hl.descr);
        return false;
    }
    if (hi.ndim != 3 || hl.ndim != 3 || hi.shape[0] != hl.shape[0] ||
        hi.shape[1] != hl.shape[1] || hi.shape[2] != hl.shape[2]) {
        fprintf(stderr, "error: --train-teacher: the two arrays must share one "
                "[lines, positions, k] shape\n");
        return false;
    }
    if (hi.shape[0] != n_ex) {
        fprintf(stderr, "error: --train-teacher has %lld lines, the --train "
                "file %d\n", (long long)hi.shape[0], n_ex);
        return false;
    }
    if (hi.shape[2] < 1 || hi.shape[2] > KD_K_MAX || hi.shape[2] > m->n_vocab) {
        fprintf(stderr, "error: --train-teacher: k must be 1..%d and at most "
                "the vocabulary (got %lld)\n", KD_K_MAX, (long long)hi.shape[2]);
        return false;
    }
    if (hi.shape[1] < 1 || hi.shape[1] > m->n_ctx) {
        fprintf(stderr, "error: --train-teacher: %lld positions per line, "
                "outside 1..%d (the context)\n", (long long)hi.shape[1], m->n_ctx);
        return false;
    }
    tt->n = (int)hi.shape[0];
    tt->p = (int)hi.shape[1];
    tt->k = (int)hi.shape[2];
    tt->off_i = hi.data_offset;
    tt->off_l = hl.data_offset;
    int64_t body = (int64_t)tt->n * tt->p * tt->k * 4;
    if (npy_file_size(tt->fi) != tt->off_i + body ||
        npy_file_size(tt->fl) != tt->off_l + body) {
        fprintf(stderr, "error: --train-teacher: a file's size does not match "
                "its [%d, %d, %d] shape\n", tt->n, tt->p, tt->k);
        return false;
    }
    int max_n = 0;
    for (int i = 0; i < n_ex; i++) {
        if (exs[i].n - exs[i].first > tt->p) {
            fprintf(stderr, "error: --train-teacher has %d positions per line; "
                    "line %d has %d completion tokens\n", tt->p, i + 1,
                    exs[i].n - exs[i].first);
            return false;
        }
        if (exs[i].n > max_n) max_n = exs[i].n;
    }
    // every row the run uses, once; stamp[id] marks the ids of the current
    // row, so a repeat is one comparison
    int V = m->n_vocab;
    int32_t *ids = malloc(sizeof *ids * (size_t)(max_n - 1) * tt->k);
    float *lp = malloc(sizeof *lp * (size_t)(max_n - 1) * tt->k);
    int64_t *stamp = malloc(sizeof *stamp * (size_t)V);
    bool ok = ids && lp && stamp;
    if (!ok) fprintf(stderr, "error: out of memory checking --train-teacher\n");
    if (stamp) for (int j = 0; j < V; j++) stamp[j] = -1;
    for (int i = 0; ok && i < m->n_suppress; i++) stamp[m->suppress[i]] = -2;
    int64_t row_no = 0;
    for (int i = 0; ok && i < n_ex; i++) {
        if (!train_teacher_rows(tt, i, &exs[i], ids, lp)) {
            fprintf(stderr, "error: --train-teacher: cannot read line %d's "
                    "rows\n", i + 1);
            ok = false;
            break;
        }
        for (int t = exs[i].first - 1; ok && t < exs[i].n - 1; t++, row_no++) {
            const int32_t *ri = ids + (size_t)t * tt->k;
            const float *rl = lp + (size_t)t * tt->k;
            double S = 0;
            const char *bad = NULL;
            for (int c = 0; c < tt->k && !bad; c++) {
                if (ri[c] < 0 || ri[c] >= V) bad = "an id outside the vocabulary";
                else if (stamp[ri[c]] == -2) bad = "a token this model suppresses";
                else if (stamp[ri[c]] == row_no) bad = "the same id twice";
                else if (!fp_finite_f32(rl[c]))
                    bad = "a log-probability that is not finite";
                else { stamp[ri[c]] = row_no; S += exp((double)rl[c]); }
            }
            if (!bad && S > 1.0 + 1e-4)
                bad = "probabilities summing past one";
            for (int c = 0; c < tt->k; c++)
                if (ri[c] >= 0 && ri[c] < V && stamp[ri[c]] == row_no)
                    stamp[ri[c]] = -1;
            if (bad) {
                fprintf(stderr, "error: --train-teacher line %d position %d "
                        "lists %s\n", i + 1, t - (exs[i].first - 1), bad);
                ok = false;
            }
        }
    }
    free(ids);
    free(lp);
    free(stamp);
    return ok;
}

// R8.17: the learning rate of optimizer step s (0-based): a linear warmup
// over --lr-warmup steps, then constant, or a cosine from --lr down to
// --lr-floor x --lr at the last step (a distillation pipeline's schedule(),
// with the floor as a flag).
static double train_lr_at(const cli_opts *o, int s) {
    return train_lr_schedule_at(o->train_lr, s, o->lr_warmup,
                                o->lr_schedule, o->train_steps, o->lr_floor);
}

// Where a run stands: optimizer steps done, and rows consumed (the next row is
// cursor % n_ex). A checkpoint's sidecar carries both.
typedef struct {
    int step;
    long long cursor;
} train_state;

// A --train-eval set: LABEL=ROWS[,TEACHER], loaded like --train (the id form
// when it has a teacher) and evaluated with no update.
typedef struct {
    char label[64];
    const char *rows_path, *teacher_dir;
    char *spec;                    // the spec, split in place
    train_ex *exs;
    int n_ex;
    train_teacher tt;
    bool has_tt;
    double base, last;             // its loss at step 0 and at the latest eval
    bool has_base;
} train_eval_set;

static void train_evals_free(train_eval_set *ev, int n) {
    for (int i = 0; i < n; i++) {
        train_examples_free(ev[i].exs, ev[i].n_ex);
        if (ev[i].has_tt) train_teacher_close(&ev[i].tt);
        free(ev[i].spec);
    }
}

static bool train_evals_open(cli_opts *o, cli_run *rt, int wctx, int eot_id,
                             train_eval_set *ev) {
    for (int i = 0; i < o->n_eval; i++) {
        train_eval_set *e = &ev[i];
        e->spec = strdup(o->eval_spec[i]);
        char *eq = e->spec ? strchr(e->spec, '=') : NULL;
        if (!eq || eq == e->spec || (size_t)(eq - e->spec) >= sizeof e->label) {
            fprintf(stderr, "error: --train-eval %s: expected LABEL=ROWS[,TEACHER] "
                    "with a label of 1..%d characters\n", o->eval_spec[i],
                    (int)sizeof e->label - 1);
            return false;
        }
        *eq = '\0';
        snprintf(e->label, sizeof e->label, "%s", e->spec);
        for (int j = 0; j < i; j++)
            if (!strcmp(ev[j].label, e->label)) {
                fprintf(stderr, "error: --train-eval label %s given twice\n", e->label);
                return false;
            }
        e->rows_path = eq + 1;
        char *comma = strchr(eq + 1, ',');
        if (comma) { *comma = '\0'; e->teacher_dir = comma + 1; }
        if (!train_examples_load(&rt->tok, rt->m.n_vocab, rt->m.vision, e->rows_path, o->no_bos, wctx,
                                 eot_id, o->train_eot, e->teacher_dir != NULL,
                                 &e->exs, &e->n_ex))
            return false;
        if (e->teacher_dir) {
            e->has_tt = true;
            if (!train_teacher_open(e->teacher_dir, &rt->m, e->exs, e->n_ex, &e->tt))
                return false;
        }
    }
    return true;
}

// `s` on f as a JSON string. A label or a path is the caller's text: between
// quotes as it stood, a quote or a backslash in it made the line one no reader
// parses (the stop file's path, #542; the eval labels, R6.68.80).
static void fput_json_str(FILE *f, const char *s) {
    sbuf b = {0};
    sb_str(&b, s);
    if (b.s && !b.failed) fwrite(b.s, 1, b.n, f);
    else fputs("\"\"", f);
    free(b.s);
}

static inline bool train_vision_use_gpu(const model_t *m) {
    return m && (m->train_dev || (m->vision && m->vision->lora && m->vision->lora->train_gpu));
}

static bool train_mm_populate_eval_embeds(runner_vision_model *vm, train_ex *ex,
                                          bool allow_gpu, bool count_products) {
    if (!ex || !ex->mm || !vm) return true;
    char verr[256] = "";
    for (int k = 0; k < ex->n_imgs; k++) {
        runner_vision_embed emb = {0};
        if (!runner_vision_lora_forward_frozen(vm, ex->imgs[k].chw, ex->imgs[k].img_h,
                                               ex->imgs[k].img_w, allow_gpu, count_products,
                                               &emb, verr, sizeof verr)) {
            fprintf(stderr, "error: vision encode failed: %s\n", verr);
            return false;
        }
        size_t eb = (size_t)ex->mm->spans[k].n_tokens * (size_t)ex->mm->spans[k].proj_dim * sizeof(float);
        memcpy(ex->mm->spans[k].embeds, emb.data, eb);
        runner_vision_embed_free(&emb);
    }
    ex->mm->epoch++;
    ex->mm_encoded = true;
    return true;
}

// Every set once, no update: one JSON line {"step","eval":{LABEL:{...}}} with
// the mean loss per (weighted) position, as the training loss is, and the two
// top-1 agreements (model_lora_eval_row). Every set is evaluated before the
// line is written: a set whose loss is not finite stops the run (exit 1), as
// a training step's loss does, and no half line or NaN reaches the log or
// the kill rule's baseline (R6.68.115).
static bool train_evals_run(cli_opts *o, cli_run *rt, train_eval_set *ev, int step,
                            int32_t *tids, float *tlp) {
    lora_eval_acc *accs = calloc((size_t)o->n_eval, sizeof *accs);
    if (!accs) {
        fprintf(stderr, "error: out of memory for --train-eval\n");
        return false;
    }
    for (int i = 0; i < o->n_eval; i++) {
        train_eval_set *e = &ev[i];
        lora_eval_acc *acc = &accs[i];
        for (int r = 0; r < e->n_ex; r++) {
            lora_teacher tch = { e->has_tt ? e->tt.k : 0, tids, tlp };
            if (e->has_tt && !train_teacher_rows(&e->tt, r, &e->exs[r], tids, tlp)) {
                fprintf(stderr, "error: --train-eval %s: cannot read row %d's teacher\n",
                        e->label, r + 1);
                free(accs);
                return false;
            }
            if (e->exs[r].mm) {
                bool need_reenc = !e->exs[r].mm_encoded ||
                                  (rt->m.vision && runner_vision_lora_n_trainable(rt->m.vision) > 0);
                if (need_reenc && !train_mm_populate_eval_embeds(rt->m.vision, &e->exs[r], train_vision_use_gpu(&rt->m), false)) {
                    free(accs);
                    return false;
                }
                rt->m.mm_turn = e->exs[r].mm;
            }
            bool row_ok = model_lora_eval_row(&rt->m, e->exs[r].t, e->exs[r].n, e->exs[r].w,
                                              e->has_tt ? &tch : NULL, acc);
            rt->m.mm_turn = NULL;
            if (!row_ok) {
                fprintf(stderr, "error: --train-eval %s: row %d failed\n", e->label, r + 1);
                free(accs);
                return false;
            }
        }
        double loss = acc->weight > 0 ? acc->loss / acc->weight : 0.0;
        if (!fp_finite_f64(loss)) {
            fprintf(stderr, "error: --train-eval %s: the loss at step %d is not finite; "
                    "the run stops here, as it does on a training step's\n", e->label, step);
            free(accs);
            return false;
        }
        e->last = loss;
        if (step == 0) { e->base = e->last; e->has_base = true; }
    }
    printf("{\"step\":%d,\"eval\":{", step);
    for (int i = 0; i < o->n_eval; i++) {
        const train_eval_set *e = &ev[i];
        const lora_eval_acc *acc = &accs[i];
        double pos = acc->positions > 0 ? (double)acc->positions : 1.0;
        if (i) printf(",");
        fput_json_str(stdout, e->label);
        printf(":{\"loss\":%.6f,\"top1_topk\":%.6f,\"top1_vocab\":%.6f,"
               "\"rows\":%d,\"positions\":%ld}", e->last,
               (double)acc->top1_topk / pos, (double)acc->top1_vocab / pos, e->n_ex,
               acc->positions);
    }
    printf("}}\n");
    fflush(stdout);
    free(accs);
    return true;
}

// A checkpoint's sidecar, ADAPTER.optim: where the run stood (step, rows
// consumed), the eval sets' step-0 losses (the kill rule's baseline), the
// SHA-256 of the adapter it belongs to, and the AdamW moments. Written to a
// .partial file and installed over the old one.
static const char TRAIN_OPTIM_MAGIC[8] = "RNROPT1";

static bool train_optim_save(const char *adapter, cli_run *rt, const train_state *st,
                             const train_eval_set *ev, int n_ev) {
    char sha[65], path[4096], tmp[4200];
    if (!envelope_file_sha256(adapter, sha) ||
        snprintf(path, sizeof path, "%s.optim", adapter) >= (int)sizeof path)
        return false;
    bool made = false;
    FILE *f = plat_fopen_partial(path, "partial", tmp, sizeof tmp, &made);
    if (!f) return false;
    uint32_t ver = 1;
    int32_t step = st->step, n = n_ev;
    int64_t cursor = st->cursor;
    bool ok = fwrite(TRAIN_OPTIM_MAGIC, 8, 1, f) == 1 && fwrite(&ver, 4, 1, f) == 1 &&
              fwrite(&step, 4, 1, f) == 1 && fwrite(&cursor, 8, 1, f) == 1 &&
              fwrite(sha, 64, 1, f) == 1 && fwrite(&n, 4, 1, f) == 1;
    for (int i = 0; ok && i < n_ev; i++) {
        uint8_t has = ev[i].has_base;
        ok = fwrite(ev[i].label, sizeof ev[i].label, 1, f) == 1 &&
             fwrite(&has, 1, 1, f) == 1 && fwrite(&ev[i].base, 8, 1, f) == 1;
    }
    ok = ok && model_lora_optim_write(&rt->m, f) && fflush(f) == 0 && !ferror(f);
    if (fclose(f) != 0) ok = false;
    if (!ok || !plat_replace_file(tmp, path)) {
        if (made) plat_remove(tmp);
        fprintf(stderr, "error: cannot write the optimizer state %s\n", path);
        return false;
    }
    return true;
}

// --train-resume: the sidecar of the checkpoint --lora loaded. Refused when it
// was written for another adapter file, so moments never meet weights they
// did not come from.
static bool train_optim_load(const char *adapter, cli_run *rt, train_state *st,
                             train_eval_set *ev, int n_ev) {
    char sha[65], path[4096], why[160] = "";
    if (snprintf(path, sizeof path, "%s.optim", adapter) >= (int)sizeof path ||
        !envelope_file_sha256(adapter, sha))
        return false;
    FILE *f = plat_fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "error: --train-resume: no optimizer state %s (a checkpoint "
                "--save-every, --kill-at or --stop-file wrote)\n", path);
        return false;
    }
    char magic[8], stored[65] = "";
    uint32_t ver = 0;
    int32_t step = 0, n = 0;
    int64_t cursor = 0;
    bool ok = fread(magic, 8, 1, f) == 1 && !memcmp(magic, TRAIN_OPTIM_MAGIC, 8) &&
              fread(&ver, 4, 1, f) == 1 && ver == 1 && fread(&step, 4, 1, f) == 1 &&
              fread(&cursor, 8, 1, f) == 1 && fread(stored, 64, 1, f) == 1 &&
              fread(&n, 4, 1, f) == 1 && step >= 0 && cursor >= 0 && n >= 0 && n <= 64;
    if (!ok) snprintf(why, sizeof why, "not an optimizer state this runner writes");
    else if (strcmp(stored, sha) != 0)
        snprintf(why, sizeof why, "it belongs to another adapter file"), ok = false;
    for (int i = 0; ok && i < n; i++) {
        char label[64];
        uint8_t has;
        double base;
        ok = fread(label, sizeof label, 1, f) == 1 && fread(&has, 1, 1, f) == 1 &&
             fread(&base, 8, 1, f) == 1;
        label[sizeof label - 1] = '\0';
        for (int j = 0; ok && j < n_ev; j++)
            if (has && !strcmp(ev[j].label, label)) { ev[j].base = base; ev[j].has_base = true; }
        if (!ok) snprintf(why, sizeof why, "it ends inside the eval baselines");
    }
    ok = ok && model_lora_optim_read(&rt->m, f, why, sizeof why);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "error: --train-resume: %s: %s\n", path, why);
        return false;
    }
    st->step = step;
    st->cursor = cursor;
    return true;
}

// R4: the moments a sidecar records, from the device when its are newer,
// pulled and checked before anything is installed: a pull that fails leaves
// OUT and OUT.optim as they were (the previous checkpoint's, or none).
static bool train_optim_sync(cli_opts *o, cli_run *rt, int step) {
    if (model_lora_optim_sync(&rt->m)) return true;
    fprintf(stderr, "error: nothing written for step %d: %s and its .optim are left as they "
            "were\n", step, o->train_out);
    return false;
}

// The adapter and its sidecar as OUT, and with numbered also as OUT.step-NNNNN:
// the checkpoints a resumed run starts from.
static bool train_checkpoint(cli_opts *o, cli_run *rt, const train_state *st,
                             const train_eval_set *ev, bool numbered) {
    if (!train_optim_sync(o, rt, st->step) || !model_lora_save(&rt->m, o->train_out) ||
        !train_optim_save(o->train_out, rt, st, ev, o->n_eval))
        return false;
    if (!numbered) return true;
    char path[4096];
    if (snprintf(path, sizeof path, "%s.step-%05d", o->train_out, st->step) >=
        (int)sizeof path)
        return false;
    if (!model_lora_save(&rt->m, path) || !train_optim_save(path, rt, st, ev, o->n_eval)) return false;
    // R17.9 step 4: what the record commits to, hashed from the files as written
    char opath[4200];
    if (rt->n_ckpt == rt->cap_ckpt) {
        int cap = rt->cap_ckpt ? rt->cap_ckpt * 2 : 16;
        void *p = realloc(rt->ckpt, sizeof *rt->ckpt * (size_t)cap);
        if (!p) return false;
        rt->ckpt = p;
        rt->cap_ckpt = cap;
    }
    struct train_ckpt *c = &rt->ckpt[rt->n_ckpt];
    c->step = st->step;
    c->cursor = st->cursor;
    snprintf(opath, sizeof opath, "%s.optim", path);
    if (!envelope_file_sha256(path, c->adapter) || !envelope_file_sha256(opath, c->optim)) {
        fprintf(stderr, "error: cannot hash checkpoint %s for the provenance record\n", path);
        return false;
    }
    rt->n_ckpt++;
    return true;
}

// The kill rule's verdict beside the adapter: OUT.killed.json when the run
// stops, OUT.kill-check.json when it passes.
static bool train_kill_record(cli_opts *o, const char *suffix, int step,
                              double base, double now, double rel) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s%s", o->train_out, suffix) >= (int)sizeof path)
        return false;
    FILE *f = plat_fopen(path, "w");
    if (!f) return false;
    fprintf(f, "{\"step\":%d,\"metric\":", step);
    fput_json_str(f, o->kill_metric);
    fprintf(f, ",\"baseline\":%.6f,\"now\":%.6f,"
            "\"relative_reduction\":%.6f,\"required\":%.6f}\n",
            base, now, rel, (double)o->kill_min_rel);
    return fclose(f) == 0;
}

// --train's steps: weighted cross-entropy, or with a teacher the KL to it.
// Without --train-batch, one row a step in file order with its loss summed over
// its positions (as since D4; Adam's update hardly depends on the scale); with
// it, N rows a step and the mean over all their positions. The lr follows
// train_lr_at. Returns 0, 1 on an error, 3 when the kill rule stopped the run,
// 75 when the stop file did (both after a checkpoint).
static int train_ce_steps(cli_opts *o, cli_run *rt, train_ex *exs, int n_ex,
                          int wctx, train_teacher *tt, train_eval_set *ev,
                          train_state *st, double *first_loss, double *last_loss) {
    fprintf(stderr, "train: %d example%s, %d steps, lr %g, ctx %d%s\n",
            n_ex, n_ex == 1 ? "" : "s", o->train_steps, (double)o->train_lr,
            wctx, tt ? ", objective KL to the teacher" : "");
    int B = o->train_batch > 0 ? o->train_batch : 1;
    bool mean = o->train_batch > 0;
    // teacher rows for the training set and every eval set, sized for the
    // longest row and the widest teacher of any of them
    int max_n = 1, max_k = tt ? tt->k : 0;
    for (int i = 0; i < n_ex; i++) if (exs[i].n > max_n) max_n = exs[i].n;
    for (int e = 0; e < o->n_eval; e++) {
        for (int i = 0; i < ev[e].n_ex; i++) if (ev[e].exs[i].n > max_n) max_n = ev[e].exs[i].n;
        if (ev[e].has_tt && ev[e].tt.k > max_k) max_k = ev[e].tt.k;
    }
    int32_t *tids = max_k ? malloc(sizeof *tids * (size_t)(max_n - 1) * max_k) : NULL;
    float *tlp = max_k ? malloc(sizeof *tlp * (size_t)(max_n - 1) * max_k) : NULL;
    int *rows = malloc(sizeof *rows * (size_t)B);
    float *lp = NULL;
    FILE *lpf = NULL;
    int rc = 0;
    if ((max_k && (!tids || !tlp)) || !rows) {
        fprintf(stderr, "error: out of memory for a training step's rows\n");
        rc = 1;
    }
    if (!rc && o->train_lp_path) {
        lp = malloc(sizeof *lp * (size_t)max_n);
        lpf = lp ? plat_fopen(o->train_lp_path, "w") : NULL;
        if (!lpf) {
            fprintf(stderr, "error: cannot write --train-logprobs %s\n", o->train_lp_path);
            rc = 1;
        }
    }
    if (!rc && o->n_eval && st->step == 0 && !train_evals_run(o, rt, ev, 0, tids, tlp))
        rc = 1;
    bool first = true;
    for (int step = st->step + 1; !rc && step <= o->train_steps; step++) {
        double lr = train_lr_at(o, step - 1);
        double step_t0 = plat_now();
        double loss_sum = 0, wsum = 0;
        long tokens = 0;
        bool ok = true;
        if (model_full_on(&rt->m)) model_full_grad_zero(&rt->m);
        else model_lora_grad_zero(&rt->m);
        long res_w0 = rt->m.train_res_windows;   // R8.24.1 B: did every window run resident
        for (int b = 0; ok && b < B; b++) {
            int r = (int)(st->cursor++ % n_ex);
            train_ex *ex = &exs[r];
            double loss = 0;
            train_lp_obs obs = { ex, lp, rt->m.n_vocab };
            rows[b] = r;
            bool has_vis_lora = runner_vision_lora_n_trainable(rt->m.vision) > 0;
            runner_vision_tape *vtapes[16];
            memset(vtapes, 0, sizeof vtapes);
            if (ex->mm) {
                char verr[256] = "";
                if (has_vis_lora) {
                    for (int k = 0; ok && k < ex->n_imgs; k++) {
                        size_t eb = (size_t)ex->mm->spans[k].n_tokens *
                                    (size_t)ex->mm->spans[k].proj_dim * sizeof(float);
                        memset(ex->mm->spans[k].d_embeds, 0, eb);
                        runner_vision_embed emb = {0};
                        if (!runner_vision_lora_forward_taped(rt->m.vision, ex->imgs[k].chw,
                                                              ex->imgs[k].img_h, ex->imgs[k].img_w,
                                                              &emb, &vtapes[k], verr, sizeof verr)) {
                            fprintf(stderr, "error: vision LoRA forward failed: %s\n", verr);
                            ok = false;
                        } else {
                            memcpy(ex->mm->spans[k].embeds, emb.data, eb);
                            runner_vision_embed_free(&emb);
                        }
                    }
                    ex->mm->epoch++;
                } else if (!ex->mm_encoded) {
                    ok = train_mm_populate_eval_embeds(rt->m.vision, ex, train_vision_use_gpu(&rt->m), true);
                }
            }
            if (lpf) {
                rt->m.tape_logits_cb = train_lp_observe;
                rt->m.tape_logits_ud = &obs;
            }
            rt->m.mm_turn = ex->mm;
            if (ok && tt) {
                lora_teacher tch = { tt->k, tids, tlp };
                ok = train_teacher_rows(tt, r, ex, tids, tlp);
                if (!ok)
                    fprintf(stderr, "error: --train-teacher: cannot read line "
                            "%d's rows\n", r + 1);
                ok = ok && model_lora_backward_kd(&rt->m, ex->t, ex->n, ex->w,
                                                  &tch, &loss);
            } else if (ok) {
                ok = model_lora_backward_w(&rt->m, ex->t, ex->n, ex->w, &loss);
            }
            rt->m.mm_turn = NULL;
            rt->m.tape_logits_cb = NULL;
            rt->m.tape_logits_ud = NULL;
            if (ex->mm && has_vis_lora) {
                char verr[256] = "";
                for (int k = 0; k < ex->n_imgs; k++) {
                    if (!vtapes[k]) continue;
                    if (ok) {
                        if (!runner_vision_lora_backward(rt->m.vision, vtapes[k],
                                                         ex->mm->spans[k].d_embeds,
                                                         verr, sizeof verr)) {
                            fprintf(stderr, "error: vision LoRA backward failed: %s\n", verr);
                            ok = false;
                        }
                        vtapes[k] = NULL; // freed by runner_vision_lora_backward
                    } else {
                        runner_vision_tape_free(vtapes[k]);
                        vtapes[k] = NULL;
                    }
                }
            }
            if (ok && lpf && !train_lp_write(lpf, step, r, ex, lp)) {
                fprintf(stderr, "error: cannot write --train-logprobs %s\n",
                        o->train_lp_path);
                ok = false;
            }
            // Per-token mean over the weighted positions, normalized by the
            // weights' MAGNITUDE, so a negative (GRPO-style) weight keeps the
            // loss's scale; the sign still carries the weight's sign.
            double ws = 0;
            if (ex->w) {
                for (int i = 0; i < ex->n - 1; i++) ws += ex->w[i];
            } else ws = ex->n - 1;
            loss_sum += loss;
            wsum += ws < 0 ? -ws : ws;
            tokens += ex->n;
        }
        if (!ok) {
            fprintf(stderr, "error: training backward failed at step %d\n", step);
            rc = 1;
            break;
        }
        bool resident = rt->m.train_res_windows - res_w0 == B;
        if (resident) rt->m.train_res_steps++;
        double ml = wsum > 0 ? loss_sum / wsum : loss_sum;
        bool full = model_full_on(&rt->m);
        double gmax = 0, gmean = 0;
        // R8.24.1 B R4: a step every window of which ran resident takes the
        // mean's scale, the norms and AdamW on the device; where it does not
        // (0: the reason said once), the host's below
        bool has_vis_lora_step = rt->m.vision && rt->m.vision->lora && rt->m.vision->lora->n_active > 0;
        int dev = 0;
        if (resident && !full && !has_vis_lora_step && fp_finite_f64(ml)) {
            dev = model_lora_res_adam_step(&rt->m, mean && wsum > 0 ? (float)(1.0 / wsum) : 1.0f,
                                           (float)lr, (float)TRAIN_ADAM_BETA1,
                                           (float)TRAIN_ADAM_BETA2, (float)TRAIN_ADAM_EPS,
                                           o->weight_decay, step, &gmax, &gmean);
            if (dev == -1) { rc = 1; break; }
        }
        double tn0 = plat_now();
        if (!dev && mean && wsum > 0) {
            if (full) model_full_grad_scale(&rt->m, (float)(1.0 / wsum));
            else model_lora_grad_scale(&rt->m, (float)(1.0 / wsum));
        }
        bool norms_ok = dev || !fp_finite_f64(ml) ||
                        (full ? model_full_grad_norms(&rt->m, &gmax, &gmean)
                              : model_lora_grad_norms(&rt->m, &gmax, &gmean));
        if (!dev && fp_finite_f64(ml) && rt->m.train_dev && getenv("RUNNER_TRAIN_PROF"))
            fprintf(stderr, "train-prof: the scale and norms on the host %.3fs\n", plat_now() - tn0);
        if (dev == -2 || !fp_finite_f64(ml) || !norms_ok) {
            fprintf(stderr, "error: step %d: the loss or a gradient is not finite; "
                    "the adapter stays as step %d left it\n", step, step - 1);
            rc = 1;
            break;
        }
        // Gate A2's hook (R8.25.2): the first step's gradient, before the step
        if (full && step == 1 && getenv("RUNNER_TRAIN_FULL_DUMP") &&
            !model_full_dump(&rt->m, getenv("RUNNER_TRAIN_FULL_DUMP"),
                             getenv("RUNNER_TRAIN_FULL_DUMP_TENSORS"))) {
            fprintf(stderr, "error: cannot write RUNNER_TRAIN_FULL_DUMP\n");
            rc = 1;
            break;
        }
        if (dev != 1 && !train_adam_step(o, rt, step, lr)) { rc = 1; break; }
        st->step = step;
        if (first) { *first_loss = ml; first = false; }
        *last_loss = ml;
        // step_s / tok_s: wall time and TRAINING tokens/sec (forward +
        // backward + optimizer, not inference throughput). Reporting
        // fields only — the reproducibility contract covers the loss
        // and the adapter bytes, never the clock.
        double step_s = plat_now() - step_t0;
        if (!o->replay_train) {
            printf("{\"step\":%d,\"example\":%d,\"tokens\":%ld,\"loss\":%.6f,\"lr\":%.6g,"
                   "\"grad_norm_max\":%.6g,\"grad_norm_mean\":%.6g", step, rows[0],
                   tokens, ml, lr, gmax, gmean);
            if (mean) {
                printf(",\"rows\":[");
                for (int b = 0; b < B; b++) printf("%s%d", b ? "," : "", rows[b]);
                printf("]");
            }
            printf(",\"step_s\":%.2f,\"tok_s\":%.1f}\n", step_s,
                   step_s > 0 ? (double)tokens / step_s : 0.0);
            fflush(stdout);
        }
        // after the step: the evals, the checkpoint, the kill rule, then the
        // stop file, the order a distillation pipeline checks them in
        if (o->n_eval && ((o->eval_every && step % o->eval_every == 0) ||
                          step == o->train_steps || step == o->kill_at) &&
            !train_evals_run(o, rt, ev, step, tids, tlp)) {
            rc = 1;
            break;
        }
        if (o->save_every > 0 && (step % o->save_every == 0 || step == o->train_steps) &&
            !train_checkpoint(o, rt, st, ev, true)) {
            rc = 1;
            break;
        }
        if (o->replay_stop_at > 0 && step >= o->replay_stop_at) break;   // a segment replay's B
        if (o->kill_at && step == o->kill_at) {
            train_eval_set *k = NULL;
            for (int e = 0; e < o->n_eval; e++)
                if (!strcmp(ev[e].label, o->kill_metric)) k = &ev[e];
            double rel = k->has_base && k->base != 0 ? (k->base - k->last) / k->base : 0.0;
            bool pass = k->has_base && rel >= o->kill_min_rel;
            if (!o->replay_train && !train_kill_record(o, pass ? ".kill-check.json" : ".killed.json", step,
                                   k->base, k->last, rel)) {
                fprintf(stderr, "error: cannot write the kill rule's record\n");
                rc = 1;
                break;
            }
            if (!pass) {
                if (!o->replay_train && !train_checkpoint(o, rt, st, ev, true)) { rc = 1; break; }
                printf("{\"killed\":{\"step\":%d,\"metric\":", step);
                fput_json_str(stdout, o->kill_metric);
                printf(",\"baseline\":%.6f,"
                       "\"now\":%.6f,\"relative_reduction\":%.6f,\"required\":%.6f}}\n",
                       k->base, k->last, rel, (double)o->kill_min_rel);
                fflush(stdout);
                rc = 3;
                break;
            }
        }
        if (o->stop_file && plat_file_readable(o->stop_file)) {
            if (!train_checkpoint(o, rt, st, ev, true)) { rc = 1; break; }
            printf("{\"yield\":");
            fput_json_str(stdout, o->stop_file);
            printf(",\"step\":%d}\n", step);
            fflush(stdout);
            rc = 75;
            break;
        }
    }
    if (lpf && fclose(lpf) != 0 && !rc) {
        fprintf(stderr, "error: cannot write --train-logprobs %s\n", o->train_lp_path);
        rc = 1;
    }
    free(lp);
    free(tids);
    free(tlp);
    free(rows);
    return rc;
}

// D7: the provenance record, written beside every adapter — the
// reproducibility claim in checkable form. Two runs with the same
// base/data/seed/config must produce the same adapter_sha256.
// from_adapter: the record's input for the adapter a run continued from
// (lineage_put_input JSON, taken before the first step), or NULL when the run
// started a fresh one.
static bool train_has_recurrent(const model_t *m) {
    if (m->qwen35 || m->clef != NULL) return true;
    for (int l = 0; l < m->n_layer; l++)
        if (m->layers[l].recurrent) return true;
    return false;
}

#ifdef _WIN32
#define TRAIN_ENVIRON _environ
#else
extern char **environ;
#define TRAIN_ENVIRON environ
#endif

// The run's RUNNER_ variables outside the inert set, as JSON members
// ("NAME":"value") into *json, and their names comma-joined into names. A value
// whose name says it may be a credential is written as "(set)". Returns how many.
static int train_environment(sbuf *json, char *names, size_t cap) {
    int count = 0;
    size_t nn = 0;
    if (cap) names[0] = 0;
    for (char **e = TRAIN_ENVIRON; e && *e; e++) {
        const char *eq = strchr(*e, '=');
        if (!eq || !train_env_counts(*e, (size_t)(eq - *e))) continue;
        bool secret = train_env_is_secret(*e, (size_t)(eq - *e));
        if (json) {
            sb_lit(json, count ? ",\"" : "\"");
            sb_esc(json, *e, (size_t)(eq - *e));
            sb_lit(json, "\":\"");
            if (secret) sb_lit(json, "(set)");
            else sb_esc(json, eq + 1, strlen(eq + 1));
            sb_lit(json, "\"");
        }
        int k = snprintf(names + nn, cap > nn ? cap - nn : 0, "%s%.*s", count ? "," : "", (int)(eq - *e), *e);
        if (k > 0 && nn + (size_t)k < cap) nn += (size_t)k;
        count++;
    }
    return count;
}

// R17.9: dirty when the Makefile stamped it so, or when a test marks it
// (RUNNER_TEST_BUILD_DIRTY=1, which can add dirt and never take it away).
static bool train_build_dirty(void) {
    bool dirty = false;
    provenance_build_commit(&dirty);
    const char *t = getenv("RUNNER_TEST_BUILD_DIRTY");
    return dirty || (t && !strcmp(t, "1"));
}

static void train_reason(sbuf *why, const char *text) {
    if (!why) return;
    sb_lit(why, why->n ? ",\"" : "\"");
    sb_esc(why, text, strlen(text));
    sb_lit(why, "\"");
}

// The reasons that hold for a run of any build, into *why: a RUNNER_ switch
// outside the inert set, and a dirty build. False when there is one.
static bool train_common_reasons(sbuf *why) {
    char names[512], buf[700];
    bool clean = true;
    if (train_environment(NULL, names, sizeof names)) {
        clean = false;
        snprintf(buf, sizeof buf, "environment: %s set, a switch not known to be inert on every model", names);
        train_reason(why, buf);
    }
    if (train_build_dirty()) {
        clean = false;
        train_reason(why, "build.dirty: the source is not a commit, so no other machine can build this binary");
    }
    return clean;
}

// The run's claim, and into *why (JSON strings, comma-joined) every reason it
// is not cpu-t3-exact. R17.9: a T3 run is exact only when everything that
// decides its bytes is in the record and is the same on every ISA: no RUNNER_
// switch outside the inert set, and a build whose source is a clean commit.
static const char *train_determinism(const cli_opts *o, const cli_run *rt,
                                     const train_teacher *tt, bool device_products, sbuf *why) {
    bool vis_train_dev = rt->m.vision && rt->m.vision->lora && rt->m.vision->lora->train_gpu;
    if (rt->m.train_dev || vis_train_dev) {
        train_reason(why, device_products ? "--train-gpu: products ran on the GPU"
                    : "--train-gpu: device mode was on; no product was recorded on the device");
        return "gpu-within-tolerance";
    }
#ifdef RUNNER_T3_BUILD
    // Cross-ISA byte exactness under T3=1 is verified only for dense LoRA
    // cross-entropy whose weight formats all have canonical-order kernels; DPO
    // and teacher call double libm, DeltaNet uses log1pf/erff outside pmath.h,
    // and MoE/full-weight or canon-gap formats lack cross-ISA checks.
    char gaps[128] = "", buf[700];
    bool exact = true;
    // R6.137: the reasons that name a C-library call come from the one table the
    // replay's cause line reads (train_record_c_library_reason, src/train_record.c).
    if (o->dpo_path) { exact = false; train_reason(why, train_record_c_library_reason(TRAIN_CLIB_DPO)); }
    if (tt) { exact = false; train_reason(why, train_record_c_library_reason(TRAIN_CLIB_KL_TEACHER)); }
    if (model_full_on(&rt->m)) { exact = false; train_reason(why, "--train-full: no cross-ISA check of full-weight training"); }
    if (rt->m.vision) { exact = false; train_reason(why, "--mmproj: vision encoder uses ISA-native math"); }
    if (rt->m.n_expert) { exact = false; train_reason(why, "mixture of experts: no cross-ISA check"); }
    if (train_has_recurrent(&rt->m)) { exact = false; train_reason(why, train_record_c_library_reason(TRAIN_CLIB_RECURRENT)); }
    if (!model_canon_gaps(&rt->m, gaps, sizeof gaps) || gaps[0]) {
        exact = false;
        snprintf(buf, sizeof buf, "no canonical-order kernel for %s", gaps[0] ? gaps : "a weight type");
        train_reason(why, buf);
    }
    if (!train_common_reasons(why)) exact = false;
    if (!provenance_build_commit(NULL) && !train_build_dirty()) {
        exact = false;
        train_reason(why, "build.commit unknown: the source is not named, so no other machine can build this binary");
    }
    if (exact) return "cpu-t3-exact";
#else
    (void)o; (void)tt;
    train_reason(why, "not a T3 build: the dot products run in the ISA-native order");
    train_common_reasons(why);
#endif
    return "cpu-same-binary";
}

static bool train_record(cli_opts *o, cli_run *rt, const char *load_path,
                         const char *from_adapter, const char *images_sha, const train_teacher *tt,
                         const train_eval_set *ev, int resumed_at,
                         const char *resume_optim_sha, int wctx, int eot_id,
                         double first_loss, double last_loss) {
    char bsha[65] = "", dsha[65] = "", asha[65] = "", xsha[65] = "";
    const char *data_path = o->dpo_path ? o->dpo_path : o->train_path;
    bool hash_ok = envelope_file_sha256(load_path, bsha) &&
                   envelope_file_sha256(data_path, dsha) &&
                   envelope_file_sha256(o->train_out, asha);
    int on_dev = 0, on_cpu = 0;
    size_t dev_b = 0, cpu_b = 0, bud = 0;
    bool bud_set = false;
    long dn_dev = 0, dn_failed = 0, ab_dev = 0, ab_failed = 0;
    if (rt->m.train_dev) {
        gpu_train_placement(&rt->m, &on_dev, &dev_b, &on_cpu, &cpu_b, &bud, &bud_set);
        gpu_train_dn_counts(&rt->m, &dn_dev, &dn_failed);
        gpu_train_attn_counts(&rt->m, &ab_dev, &ab_failed);
    }
    long ink2_xdev = 0;   // Inkling's expert products the device ran (their stacks are resident on the CPU)
    if (rt->m.ink2 && rt->m.train_dev) {
        long xh = 0, xf = 0;
        model_inkling2_train_expert_counts(&rt->m, &ink2_xdev, &xh, &xf);
    }
    long ncc[8] = { 0 };   // NemoChonk's products by kind and side (model_nemochonk_train_counts)
    if (rt->m.nemochonk && rt->m.train_dev) model_nemochonk_train_counts(&rt->m, ncc);
    long vis_dev = (rt->m.vision && rt->m.vision->lora)
                   ? (rt->m.vision->lora->train_dev_fwd + rt->m.vision->lora->train_dev_bwd) : 0;
    bool device_products = on_dev > 0 || dn_dev > 0 || ab_dev > 0 || ink2_xdev > 0
                      || ncc[0] > 0 || ncc[2] > 0 || ncc[4] > 0 || ncc[6] > 0
                      || rt->m.train_res_steps > 0 || rt->m.train_res_adam_steps > 0
                      || vis_dev > 0;
    // The running binary's own hash and build identity, so a report tells
    // "same executable" from "same source": determinism is artifact-level (same
    // binary and inputs, same adapter bytes); another ISA profile changes the
    // bytes through libm transcendentals while behaviour stays put.
    char *exe_path = plat_executable_path();
    hash_ok = hash_ok && exe_path &&
              envelope_file_sha256(exe_path, xsha);
    free(exe_path);
    if (!hash_ok) {
        fprintf(stderr, "error: cannot hash every training artifact "
                "for the provenance record\n");
        return false;
    }
    sbuf rec = {0};
    sb_lit(&rec, "{\"schema_version\":\"xyntetik.runner.train.v1\","
                 "\"runner\":\"");
    sb_esc(&rec, RUNNER_VERSION, strlen(RUNNER_VERSION));
    sb_lit(&rec, "\",\"build\":{\"binary_sha256\":\"");
    sb_lit(&rec, xsha);
    sb_lit(&rec, "\",\"compiler\":\"");
    sb_esc(&rec, __VERSION__, strlen(__VERSION__));
    sb_lit(&rec, "\",\"os\":\"");
    const char *build_os =
#ifdef _WIN32
            "windows";
#elif defined(__APPLE__)
            "macos";
#else
            "linux";
#endif
    sb_lit(&rec, build_os);
    sb_lit(&rec, "\",\"arch\":\"");
    const char *build_arch = RUNNER_BUILD_ARCH;
    sb_lit(&rec, build_arch);
    sb_lit(&rec, "\",\"flavor\":\"");
    sb_lit(&rec, RUNNER_BUILD_FLAVOR ? RUNNER_BUILD_FLAVOR : "default");
    // R6.137: the math the binary uses, beside the flavor, as --caps names it.
    // The macro is a bare string; the quote that opens the commit emission
    // closes the "math" value, the same pattern the flavor block uses.
    sb_lit(&rec, "\",\"math\":\"");
    sb_lit(&rec, RUNNER_BUILD_MATH);
    bool build_dirty = train_build_dirty();
    const char *build_commit = provenance_build_commit(NULL);
    sb_lit(&rec, "\",\"commit\":");
    if (build_commit) {
        sb_lit(&rec, "\"");
        sb_esc(&rec, build_commit, strlen(build_commit));
        sb_lit(&rec, build_dirty ? "\",\"dirty\":true" : "\",\"dirty\":false");
    } else {
        sb_lit(&rec, build_dirty ? "null,\"dirty\":true" : "null,\"dirty\":null");
    }
    sbuf why = {0};
    // R6.137: the platform beside the record's build identity. A top-level
    // object, not inside "environment" (the replay refuses non-switch keys in
    // that block). Only what this host actually says about the C library:
    // "glibc" with the running binary's version on glibc, else "unknown".
    char host_libc[32], host_version[128];
    train_record_host_platform(host_libc, sizeof host_libc, host_version, sizeof host_version);
    sb_lit(&rec, "},");   // close the build object
    train_record_platform_json(&rec, host_libc, host_version);
    sb_lit(&rec, ",\"determinism\":\"");
    const char *word = train_determinism(o, rt, tt, device_products, &why);
    sb_lit(&rec, word);
    sb_lit(&rec, "\"");
    if (why.n) {
        sb_lit(&rec, ",\"determinism_reasons\":[");
        sb_lit(&rec, why.s);
        sb_lit(&rec, "]");
    }
    free(why.s);
    // R17.9: what else decided the bytes. The model overrides the run took
    // (--rope-base, --rope-scale, --yarn-factor: each moves a forward; --mtp
    // does not, training never reads the predictor), and its switches
    // (train_env_counts).
    if (o->mp.rope_base > 0 || o->mp.rope_scale > 0 || o->mp.yarn_factor > 0) {
        bool first = true;
        sb_lit(&rec, ",\"model_overrides\":{");
        if (o->mp.rope_base > 0) { sb_fmt(&rec, "\"rope_base\":%.9g", (double)o->mp.rope_base); first = false; }
        if (o->mp.rope_scale > 0) { sb_fmt(&rec, "%s\"rope_scale\":%.9g", first ? "" : ",", (double)o->mp.rope_scale); first = false; }
        if (o->mp.yarn_factor > 0) sb_fmt(&rec, "%s\"yarn_factor\":%.9g", first ? "" : ",", (double)o->mp.yarn_factor);
        sb_lit(&rec, "}");
    }
    {
        sbuf env = {0};
        char names[512];
        if (train_environment(&env, names, sizeof names)) {
            sb_lit(&rec, ",\"environment\":{");
            sb_lit(&rec, env.s);
            sb_lit(&rec, "}");
        }
        free(env.s);
    }
    sb_lit(&rec, ",\"base\":");
    lineage_put_input(&rec, load_path, bsha);
    if (rt->m.vision && o->mmproj_path) {
        char mmsha[65] = "";
        sb_lit(&rec, ",\"mmproj\":");
        if (!envelope_file_sha256(o->mmproj_path, mmsha) ||
            !lineage_put_input(&rec, o->mmproj_path, mmsha)) {
            fprintf(stderr, "error: cannot hash --mmproj %s for the provenance record\n", o->mmproj_path);
            free(rec.s);
            return false;
        }
        const char *vms = runner_vision_lora_effective_scope(rt->m.vision);
        sb_fmt(&rec, ",\"vision_lora\":\"%s\"", vms);
    }
    if (from_adapter) {
        sb_lit(&rec, ",\"from_adapter\":");
        sb_lit(&rec, from_adapter);
    }
    sb_lit(&rec, ",\"objective\":\"");
    sb_lit(&rec, o->dpo_path ? "dpo" : tt ? "kl-to-teacher" : "weighted-cross-entropy");
    if (o->dpo_path) sb_fmt(&rec, "\",\"dpo_beta\":%g", (double)o->dpo_beta);
    else sb_lit(&rec, "\"");
    // the teacher is an input like the data: both arrays, hashed, and k
    if (tt) {
        sb_fmt(&rec, ",\"teacher\":{\"k\":%d,\"positions\":%d,\"topk_idx\":",
               tt->k, tt->p);
        if (!lineage_put_input(&rec, tt->idx_path, NULL)) hash_ok = false;
        sb_lit(&rec, ",\"topk_logp\":");
        if (!lineage_put_input(&rec, tt->logp_path, NULL)) hash_ok = false;
        sb_lit(&rec, "}");
        if (!hash_ok) {
            fprintf(stderr, "error: cannot hash the teacher for the "
                    "provenance record\n");
            free(rec.s);
            return false;
        }
    }
    sb_lit(&rec, ",\"data\":");
    lineage_put_input(&rec, data_path, dsha);
    if (images_sha && images_sha[0])
        sb_fmt(&rec, ",\"images_sha256\":\"%s\"", images_sha);
    if (o->unlearn_parent) {
        // R17.9(c): the parent record, the dropped rows by digest only (D stays
        // with whoever holds the data), how many rows went and how many lines D
        // listed (one listed line can take out several rows)
        char dsh[65] = "";
        if (!envelope_file_sha256(o->unlearn_drop, dsh)) hash_ok = false;
        sb_lit(&rec, ",\"unlearn\":{\"parent_record\":");
        if (!lineage_put_input(&rec, o->unlearn_parent, NULL)) hash_ok = false;
        sb_fmt(&rec, ",\"dropped_sha256\":\"%s\",\"dropped_count\":%d,\"dropped_distinct\":%d}",
               dsh, o->unlearn_count, o->unlearn_distinct);
    }
    sb_lit(&rec, rt->m.kv_f32 ? ",\"kv_cache\":\"f32\"" : ",\"kv_cache\":\"f16\"");
    if (model_full_on(&rt->m)) {
        // R8.25.2: what was trained, and through which type (the masters are
        // the base file's own f32 tensors, named under "base")
        uint64_t fp = 0;
        int fn = model_full_count(&rt->m, &fp);
        sb_fmt(&rec, ",\"full_weight\":{\"tensors\":%d,\"params\":%llu,\"read_type\":\"f32\","
               "\"slots\":\"attn q k v o, ffn gate up down\"}", fn, (unsigned long long)fp);
    }
    sb_fmt(&rec,
            ",\"seed\":%llu,\"lora_rank\":%d,\"alpha\":%g,\"lora_scale\":%g,"
            "\"lr\":%g,\"steps\":%d,\"ctx\":%d,"
            "\"end_of_turn\":%s,\"eot_id\":%d,\"no_bos\":%s,"
            "\"adamw\":{\"beta1\":" TRAIN_STR(TRAIN_ADAM_BETA1)
            ",\"beta2\":" TRAIN_STR(TRAIN_ADAM_BETA2)
            ",\"eps\":" TRAIN_STR(TRAIN_ADAM_EPS)
            ",\"weight_decay\":%g},"
            "\"recipe\":{\"schedule\":\"%s\",\"warmup\":%d,\"floor\":%g,"
            "\"batch\":%d,\"loss\":\"%s\"},"
            "\"loss_first\":%.6f,\"loss_last\":%.6f,",
            (unsigned long long)(o->seed_given ? o->seed : 0),
            model_lora_rank(&rt->m), (double)rt->m.lora_alpha,
            from_adapter ? (double)o->lora_scale : 1.0,
            (double)o->train_lr, o->train_steps, wctx,
            o->train_eot ? "true" : "false", eot_id, o->no_bos ? "true" : "false",
            (double)o->weight_decay, o->lr_schedule == 1 ? "cosine" : "constant",
            o->lr_warmup, (double)o->lr_floor,
            o->train_batch > 0 ? o->train_batch : 1,
            o->train_batch > 0 ? "position-mean" : "row-sum",
            first_loss, last_loss);
    // R8.19: a device-mode run names its device; its adapter is the CPU's
    // within tolerance, so a reader comparing two records must know
    bool vis_train_dev = rt->m.vision && rt->m.vision->lora && rt->m.vision->lora->train_gpu;
    if (rt->m.train_dev || vis_train_dev) {
        // the build's device: CUDA, or (Metal training) the Apple GPU
        const char *dev_word = !strcmp(FIT_GPU_BACKEND, "metal") ? "Metal" : "CUDA";
        char gname[128];
        snprintf(gname, sizeof gname, "%s GPU", dev_word);
        gpu_available(gname, (int)sizeof gname);
        int k_placed = 0, k_mats = 0, k_exp = 0;
        size_t k_exp_b = 0;
        long k_out = 0, k_guard = 0, k_fail = 0, kx_dev = 0, kx_host = 0, kx_fail = 0, kx_up = 0, kx_ev = 0;
        size_t kx_peak = 0, kx_cap = 0;
        bool kx_off = false;
        if (rt->m.ink2 && rt->m.train_dev) {
            model_inkling2_train_counts(&rt->m, &k_placed, &k_mats, &k_exp, &k_exp_b, &k_out, &k_guard, &k_fail);
            model_inkling2_train_expert_counts(&rt->m, &kx_dev, &kx_host, &kx_fail);
            gpu_train_ink2_expert_stats(&rt->m, &kx_up, &kx_ev, &kx_peak, &kx_cap, &kx_off);
        }
        // the experts' products: all on the device, mixed, or the CPU's (their stacks resident on the CPU either way)
        const char *kx_where = kx_dev > 0 && kx_host == 0 ? "device" : kx_dev > 0 ? "mixed" : "cpu";
        if (device_products && rt->m.ink2 && rt->m.train_dev)
            fprintf(stderr, "train-gpu: training products ran on %s (%d of %d float32 matrices on the device; the "
                    "%d expert stacks resident on the CPU, their products %s: %ld device calls, %ld host); every device "
                    "output is the CPU route's bits (%ld guarded outputs recomputed on the host, %ld failed calls "
                    "recomputed whole)\n", dev_word, k_placed, k_mats, k_exp, kx_where, kx_dev, kx_host, k_guard,
                    k_fail + kx_fail);
        else if (device_products && rt->m.nemochonk && rt->m.train_dev)
            fprintf(stderr, "train-gpu: training products ran on %s, its kernels in the CPU's order (%d weight tensors "
                    "and expert slices on the device): forward, trunk and head %ld device calls and %ld on the CPU, "
                    "experts %ld and %ld; transposed, trunk and head %ld and %ld, experts %ld and %ld; the adapter "
                    "deltas on the CPU\n", dev_word, on_dev, ncc[0], ncc[1], ncc[2], ncc[3], ncc[4], ncc[5], ncc[6],
                    ncc[7]);
        else if (device_products && !rt->m.train_dev && vis_train_dev)
            fprintf(stderr, "train-gpu: vision encoder products ran on %s (%ld forward, %ld transposed calls; text trunk on CPU)\n",
                    dev_word, rt->m.vision->lora->train_dev_fwd, rt->m.vision->lora->train_dev_bwd);
        else if (device_products)
            fprintf(stderr, "train-gpu: training products ran on %s (%d weight tensors on the device); "
                    "the adapter matches a CPU run within tolerance, with possible byte differences\n",
                    dev_word, on_dev);
        else
            fprintf(stderr, "train-gpu: device mode was on; no product was recorded on the device\n");
        sb_fmt(&rec, "\"products\":{\"device\":\"%s\",\"name\":\"",
               !strcmp(FIT_GPU_BACKEND, "metal") ? "metal" : "cuda");
        sb_esc(&rec, gname, strlen(gname));
        // which weights the device held: a tensor the VRAM budget kept on the
        // CPU takes the CPU's order, so two runs whose free VRAM differed can
        // write different adapters, and this says whether they did
        // the budget that decided it, and where it came from: passed back
        // as --train-gpu-budget it reproduces the split
        sb_fmt(&rec, "\",\"budget_bytes\":%llu,\"budget_from\":\"%s\","
                     "\"tensors_on_device\":%d,\"device_bytes\":%llu,"
                     "\"tensors_on_cpu\":%d,\"cpu_bytes\":%llu,"
                     "\"deltanet_device_calls\":%ld,\"deltanet_failed_calls\":%ld,"
                     "\"attention_device_calls\":%ld,\"attention_failed_calls\":%ld,"
                     "\"resident_steps\":%ld,\"resident_adam_steps\":%ld",
               (unsigned long long)bud, bud_set ? "--train-gpu-budget"
                   : !strcmp(FIT_GPU_BACKEND, "metal") ? "device working set" : "free memory",
               on_dev, (unsigned long long)dev_b, on_cpu, (unsigned long long)cpu_b,
               dn_dev, dn_failed, ab_dev, ab_failed, rt->m.train_res_steps,
               rt->m.train_res_adam_steps);
        // Inkling 2 Mini reports CPU-resident stacks separately from the device products of their decoded rows.
        // NemoChonk: its products by kind and side, the run's (the profile's counts reset each window, these do not)
        if (rt->m.nemochonk && rt->m.train_dev)
            sb_fmt(&rec, ",\"nemochonk\":{\"forward_device_calls\":%ld,\"forward_host_calls\":%ld,"
                         "\"expert_forward_device_calls\":%ld,\"expert_forward_host_calls\":%ld,"
                         "\"transposed_device_calls\":%ld,\"transposed_host_calls\":%ld,"
                         "\"expert_transposed_device_calls\":%ld,\"expert_transposed_host_calls\":%ld,"
                         "\"adapter_deltas\":\"cpu\"}",
                   ncc[0], ncc[1], ncc[2], ncc[3], ncc[4], ncc[5], ncc[6], ncc[7]);
        if (rt->m.ink2 && rt->m.train_dev)
            sb_fmt(&rec, ",\"inkling2\":{\"route\":\"reference\",\"matrices_on_device\":%d,\"matrices\":%d,"
                         "\"experts\":\"%s\",\"expert_stacks_on_cpu\":%d,\"expert_bytes\":%llu,"
                         "\"expert_device_calls\":%ld,\"expert_host_calls\":%ld,\"expert_failed_calls\":%ld,"
                         "\"expert_uploads\":%ld,\"expert_evictions\":%ld,\"expert_device_bytes_peak\":%llu,"
                         "\"expert_device_bytes_cap\":%llu,\"experts_device_off\":%s,"
                         "\"device_outputs\":%ld,\"guard_host_outputs\":%ld,\"failed_calls\":%ld}",
                   k_placed, k_mats, kx_where, k_exp, (unsigned long long)k_exp_b, kx_dev, kx_host, kx_fail, kx_up, kx_ev,
                   (unsigned long long)kx_peak, (unsigned long long)kx_cap, kx_off ? "true" : "false", k_out, k_guard,
                   k_fail + kx_fail);
        if (rt->m.vision && rt->m.vision->lora)
            sb_fmt(&rec, ",\"vision\":{\"forward_device_calls\":%ld,\"forward_host_calls\":%ld,"
                         "\"transposed_device_calls\":%ld,\"transposed_host_calls\":%ld,"
                         "\"adapter_deltas\":\"cpu\"}",
                   rt->m.vision->lora->train_dev_fwd, rt->m.vision->lora->train_host_fwd,
                   rt->m.vision->lora->train_dev_bwd, rt->m.vision->lora->train_host_bwd);
        sb_lit(&rec, "},");
    } else if (rt->m.ink2 && o->train_gpu) {
        const char *reason = train_inkling_cpu_reason;
        sb_lit(&rec, "\"products\":{\"device\":\"cpu\",\"reason\":\"");
        sb_esc(&rec, reason, strlen(reason));
        sb_lit(&rec, "\"},");
    }
    // R8.17: the held-out sets (rows and teacher hashed like the data), the
    // kill rule and the step a resumed run started from
    if (o->n_eval) {
        sb_lit(&rec, "\"evals\":[");
        for (int i = 0; i < o->n_eval && !rec.failed; i++) {
            sb_lit(&rec, i ? ",{\"label\":\"" : "{\"label\":\"");
            sb_esc(&rec, ev[i].label, strlen(ev[i].label));
            sb_lit(&rec, "\",\"rows\":");
            if (!lineage_put_input(&rec, ev[i].rows_path, NULL)) hash_ok = false;
            if (ev[i].has_tt) {
                sb_lit(&rec, ",\"topk_idx\":");
                if (!lineage_put_input(&rec, ev[i].tt.idx_path, NULL)) hash_ok = false;
                sb_lit(&rec, ",\"topk_logp\":");
                if (!lineage_put_input(&rec, ev[i].tt.logp_path, NULL)) hash_ok = false;
            }
            sb_fmt(&rec, ",\"loss_step0\":%.6f,\"loss_last\":%.6f}",
                   ev[i].has_base ? ev[i].base : -1.0, ev[i].last);
        }
        sb_lit(&rec, "],");
    }
    if (o->kill_at) {
        sb_fmt(&rec, "\"kill\":{\"at\":%d,\"metric\":\"", o->kill_at);
        sb_esc(&rec, o->kill_metric, strlen(o->kill_metric));
        sb_fmt(&rec, "\",\"min_rel\":%g},", (double)o->kill_min_rel);
    }
    if (o->train_resume) {
        sb_fmt(&rec, "\"resumed_at_step\":%d,", resumed_at);
        if (resume_optim_sha && resume_optim_sha[0])
            sb_fmt(&rec, "\"resume_optim_sha256\":\"%s\",", resume_optim_sha);
    }
    if (!hash_ok) {
        fprintf(stderr, "error: cannot hash an eval set for the provenance record\n");
        free(rec.s);
        return false;
    }
    sb_lit(&rec, model_full_on(&rt->m) ? "\"variant\":{\"path\":\"" : "\"adapter\":{\"path\":\"");
    sb_esc(&rec, plat_path_base(o->train_out), strlen(plat_path_base(o->train_out)));
    sb_lit(&rec, "\",\"sha256\":\""); sb_lit(&rec, asha);
    sb_lit(&rec, "\"}");
    // R17.9 step 4: the checkpoints this run wrote and a chain over them, bound
    // to this record: h_0 hashes the record's bytes so far (closed with "}"),
    // so the chain cannot be moved to a run of another base, data or recipe;
    // h_i = sha256("h_{i-1}|step|cursor|adapter|optim"), hex text throughout
    if (rt->n_ckpt > 0 && !rec.failed) {
        char body[65], h[65];
        sb_lit(&rec, "}");
        envelope_data_sha256(rec.s, rec.n, body);
        rec.n--;                                         // the "}" again, the chain follows
        rec.s[rec.n] = 0;
        char line[512];
        int n = snprintf(line, sizeof line, "xyntetik.runner.train.chain.v1|%s", body);
        envelope_data_sha256(line, (size_t)n, h);
        sb_fmt(&rec, ",\"checkpoints\":[");
        char h0[65];
        memcpy(h0, h, sizeof h0);
        for (int i = 0; i < rt->n_ckpt; i++) {
            const struct train_ckpt *c = &rt->ckpt[i];
            sb_fmt(&rec, "%s{\"step\":%d,\"cursor\":%lld,\"adapter_sha256\":\"%s\",\"optim_sha256\":\"%s\"}",
                   i ? "," : "", c->step, c->cursor, c->adapter, c->optim);
            n = snprintf(line, sizeof line, "%s|%d|%lld|%s|%s", h, c->step, c->cursor, c->adapter, c->optim);
            envelope_data_sha256(line, (size_t)n, h);
        }
        sb_fmt(&rec, "],\"checkpoint_chain\":{\"basis\":\"xyntetik.runner.train.chain.v1\",\"h0\":\"%s\","
               "\"head\":\"%s\"}", h0, h);
    }
    sb_lit(&rec, "}\n");
    bool ok = write_record(o->train_out, ".train.json", "train", &rec, o->sign_key);
    free(rec.s);
    return ok;
}

// --train / --train-dpo: LoRA training on the CPU path, and the provenance
// record beside the adapter.
static int run_train(cli_opts *o, cli_run *rt, int tmpl_override, const char *load_path) {
    if (o->train_path && o->dpo_path) {
        fprintf(stderr, "error: --train and --train-dpo are different "
                "objectives; pass one\n");
        return 1;
    }
    // --train: AdamW LoRA training in the serving binary, CPU reference. Plain
    // text (fixed windows, cycled) or .jsonl {"prompt","completion","weight"}
    // (prompt masked to weight 0, completion at the example weight). Same data
    // and seed give a byte-identical adapter: fixed init seed unless -s, fixed order.
    if (!train_prepare(o, rt)) return 1;
    if (rt->m.vision && rt->m.vision->lora && o->train_gpu && rt->m.vision->gpu)
        rt->m.vision->lora->train_gpu = true;
    train_ex *exs = NULL;
    int n_ex = 0;
    dpo_pair *pairs = NULL;
    int n_pair = 0;
    int wctx = o->train_ctx < rt->m.n_ctx ? o->train_ctx : rt->m.n_ctx;
    int train_tmpl = tmpl_override >= 0 ? tmpl_override
                     : template_detect(gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL), &rt->tok);
    int eot_id = train_eot_id(&rt->tok, train_tmpl);
    if (o->dpo_path) {
        if (!dpo_pairs_load(&rt->tok, o->dpo_path, o->no_bos, wctx, eot_id, o->train_eot,
                            &pairs, &n_pair)) return 1;
    } else if (!train_examples_load(&rt->tok, rt->m.n_vocab, rt->m.vision, o->train_path, o->no_bos, wctx,
                                    eot_id, o->train_eot, o->train_teacher != NULL, &exs, &n_ex)) return 1;
    char images_sha[65] = "";
    train_dataset_images_sha256(exs, n_ex, images_sha);
    if (o->replay_train && (o->replay_has_images_sha || images_sha[0])) {
        const char *want_im = o->replay_has_images_sha ? o->replay_want_images_sha : "(none)";
        const char *got_im  = images_sha[0] ? images_sha : "(none)";
        if (strcmp(want_im, got_im) != 0) {
            int mrc = 0;
            train_record_fail(&mrc, "images_sha256", want_im, got_im);
            train_examples_free(exs, n_ex);
            return mrc;
        }
    }
    if (!o->dpo_path && !o->replay_train) train_risk_warn(o, exs, n_ex, eot_id);
    train_teacher tt = {0};
    if (o->train_teacher &&
        !train_teacher_open(o->train_teacher, &rt->m, exs, n_ex, &tt)) {
        train_teacher_close(&tt);
        train_examples_free(exs, n_ex);
        return 1;
    }
    // The adapter a run continues from is an input like the base and the
    // data, identified (hash, and its own record) before the first step:
    // --train-out may name the same file, and --save-every rewrites it.
    sbuf from = {0};
    bool ok = !o->lora_path || lineage_put_input(&from, o->lora_path, NULL);
    if (!ok)
        fprintf(stderr, "error: cannot hash the --lora adapter %s for the "
                "provenance record\n", o->lora_path);
    // R8.17: the held-out sets, and on --train-resume where the run stood
    train_eval_set ev[8];
    memset(ev, 0, sizeof ev);
    train_state st = {0, 0};
    ok = ok && train_evals_open(o, rt, wctx, eot_id, ev) &&
         (!o->train_resume || train_optim_load(o->train_resume, rt, &st, ev, o->n_eval));
    if (ok && o->train_resume && rt->m.vision && o->vision_lora_mode) {
        const char *eff = runner_vision_lora_effective_scope(rt->m.vision);
        if (strcmp(o->vision_lora_mode, eff) != 0) {
            fprintf(stderr, "error: --train-resume checkpoint has vision_lora='%s', which conflicts with --vision-lora %s\n",
                    eff, o->vision_lora_mode);
            ok = false;
        }
    }
    char resume_optim_sha[65] = "";
    if (ok && o->train_resume) {
        char ropt[4096];
        if (snprintf(ropt, sizeof ropt, "%s.optim", o->train_resume) >= (int)sizeof ropt ||
            !envelope_file_sha256(ropt, resume_optim_sha)) {
            fprintf(stderr, "error: cannot hash %s.optim for the provenance record\n",
                    o->train_resume);
            ok = false;
        }
    }
    if (ok && o->train_resume)
        fprintf(stderr, "train: resuming %s at step %d (row %lld next)\n",
                o->train_resume, st.step, st.cursor % (n_ex > 0 ? n_ex : 1));
    int resumed_at = st.step;
    double first_loss = 0, last_loss = 0;
    int rc = ok ? 0 : 1;
    if (!rc && o->replay_train && o->train_resume && resumed_at != o->replay_resumed_at) {
        printf("MISMATCH resumed_at_step: expected %d, got %d\n",
               o->replay_resumed_at, resumed_at);
        rc = 2;
    }
    if (!rc && o->dpo_path)
        rc = train_dpo_steps(o, rt, pairs, n_pair, wctx, &first_loss, &last_loss) ? 0 : 1;
    else if (!rc)
        rc = train_ce_steps(o, rt, exs, n_ex, wctx, o->train_teacher ? &tt : NULL,
                            ev, &st, &first_loss, &last_loss);
    // a run that checkpoints leaves its sidecar beside the final adapter too,
    // so it can be continued past --train-steps
    bool sidecar = o->save_every > 0 || o->stop_file || o->kill_at || o->train_resume;
    char fwhy[512] = "";
    // the sidecar's moments come back before the adapter is installed
    if (!rc && sidecar && !o->replay_train && !train_optim_sync(o, rt, st.step)) rc = 1;
    if (!rc && model_full_on(&rt->m)) {
        // the variant: the -m file with the trained tensors' masters
        bool w = model_full_write(&rt->m, load_path, o->train_out, fwhy, sizeof fwhy);
        if (!w) {
            fprintf(stderr, "error: --train-full: %s\n", fwhy);
            rc = 1;
        }
    }
    if (!rc && !((model_full_on(&rt->m) || model_lora_save(&rt->m, o->train_out)) &&
                 (o->replay_train != NULL ||
                  ((!sidecar || train_optim_save(o->train_out, rt, &st, ev, o->n_eval)) &&
                   train_record(o, rt, load_path, from.s, images_sha, o->train_teacher ? &tt : NULL,
                                ev, resumed_at, resume_optim_sha, wctx, eot_id,
                                first_loss, last_loss)))))
        rc = 1;
    if (!rc && !o->replay_train)
        fprintf(stderr, "train: done — first-step loss %.4f, last-step "
                "%.4f, %s -> %s\n", first_loss, last_loss,
                model_full_on(&rt->m) ? "variant" : "adapter", o->train_out);
    free(from.s);
    train_evals_free(ev, o->n_eval);
    train_teacher_close(&tt);
    train_examples_free(exs, n_ex);
    dpo_pairs_free(pairs, n_pair);
    if (!o->replay_train) {      // R17.9 step 4: the record has what it needs (a replay compares them)
        free(rt->ckpt);
        rt->ckpt = NULL;
        rt->n_ckpt = rt->cap_ckpt = 0;
    }
    model_debug_time_report();   // RUNNER_DEBUG_TIME: the forwards' stages
    return rc;
}

static bool replay_fail(int *rc, const char *field, const char *want, const char *got) {
    return train_record_fail(rc, field, want, got);
}

static int run_replay_sample(cli_opts *o, const train_record_host *host, const train_record_opts *to);

static bool cli_prepare_replay_train(cli_opts *o, cli_replay *rp, int *rc) {
    if (o->replay_segment && (!o->replay_train || o->unlearn_audit)) {
        fprintf(stderr, "error: --segment is an option of runner attest replay RECORD\n");
        *rc = 1;
        return true;
    }
    const train_record_host host = {
        .runner_version = RUNNER_VERSION,
        .build_flavor = RUNNER_BUILD_FLAVOR,
        .build_commit = provenance_build_commit(NULL),
        .build_dirty = train_build_dirty(),
        .environ_list = TRAIN_ENVIRON,
    };
    train_record_opts to = {
        .model_path = o->model_path,
        .mmproj_path = o->mmproj_path,
        .vision_lora_mode = o->vision_lora_mode,
        .train_path = o->train_path,
        .train_out = o->train_out,
        .dpo_path = o->dpo_path,
        .train_teacher = o->train_teacher,
        .lora_path = o->lora_path,
        .train_resume = o->train_resume,
        .trust_key = o->trust_key,
        .sign_key = o->sign_key,
        .stop_file = o->stop_file,
        .train_lp_path = o->train_lp_path,
        .replay_train = o->replay_train,
        .replay_segment = o->replay_segment,
        .replay_data = o->replay_data,
        .unlearn_parent = o->unlearn_parent,
        .unlearn_drop = o->unlearn_drop,
        .unlearn_audit = o->unlearn_audit,
        .unlearn_parent_data = o->unlearn_parent_data,
        .unlearn_dropped = o->unlearn_dropped,
        .unlearn_retained = o->unlearn_retained,
        .unlearn_count = o->unlearn_count,
        .unlearn_distinct = o->unlearn_distinct,
        .allow_same_binary = o->allow_same_binary,
        .no_bos = o->no_bos,
        .train_eot = o->train_eot,
        .train_kv_f32 = o->train_kv_f32,
        .train_full = o->train_full,
        .train_gpu = o->train_gpu,
        .seed_given = o->seed_given,
        .train_gpu_budget = o->train_gpu_budget,
        .lora_rank = o->lora_rank,
        .train_steps = o->train_steps,
        .train_ctx = o->train_ctx,
        .replay_resumed_at = o->replay_resumed_at,
        .save_every = o->save_every,
        .lr_schedule = o->lr_schedule,
        .lr_warmup = o->lr_warmup,
        .train_batch = o->train_batch,
        .n_eval = o->n_eval,
        .kill_at = o->kill_at,
        .seed = o->seed,
        .lora_scale = o->lora_scale,
        .train_lr = o->train_lr,
        .dpo_beta = o->dpo_beta,
        .weight_decay = o->weight_decay,
        .lr_floor = o->lr_floor,
        .kill_min_rel = o->kill_min_rel,
        .kill_metric = o->kill_metric,
        .mp = {
            .kv_f32 = o->mp.kv_f32,
            .rope_base = o->mp.rope_base,
            .rope_scale = o->mp.rope_scale,
            .yarn_factor = o->mp.yarn_factor,
        },
    };
    for (int i = 0; i < 8; i++) to.eval_spec[i] = o->eval_spec[i];
    // R17.9 step 4b: --sample draws and replays its segments itself, after
    // the record's own checks with these options
    if (o->sample_given || o->audit_seed || o->audit_report) {
        *rc = run_replay_sample(o, &host, &to);
        return true;
    }
    bool ret = train_record_prepare(&host, &to, rp, rc);
    o->model_path = to.model_path;
    o->mmproj_path = to.mmproj_path;
    o->vision_lora_mode = to.vision_lora_mode;
    o->train_path = to.train_path;
    o->train_out = to.train_out;
    o->dpo_path = to.dpo_path;
    o->train_teacher = to.train_teacher;
    o->lora_path = to.lora_path;
    o->train_resume = to.train_resume;
    o->sign_key = to.sign_key;
    o->stop_file = to.stop_file;
    o->train_lp_path = to.train_lp_path;
    o->replay_train = to.replay_train;
    o->replay_data = to.replay_data;
    o->replay_has_images_sha = rp->has_images_sha;
    memcpy(o->replay_want_images_sha, rp->want_images_sha, sizeof o->replay_want_images_sha);
    o->unlearn_retained = to.unlearn_retained;
    o->unlearn_count = to.unlearn_count;
    o->unlearn_distinct = to.unlearn_distinct;
    o->no_bos = to.no_bos;
    o->train_eot = to.train_eot;
    o->train_kv_f32 = to.train_kv_f32;
    o->train_full = to.train_full;
    o->train_gpu = to.train_gpu;
    o->seed_given = to.seed_given;
    o->train_gpu_budget = to.train_gpu_budget;
    o->lora_rank = to.lora_rank;
    o->train_steps = to.train_steps;
    o->train_ctx = to.train_ctx;
    o->replay_resumed_at = to.replay_resumed_at;
    o->save_every = to.save_every;
    o->replay_stop_at = to.replay_stop_at;
    o->lr_schedule = to.lr_schedule;
    o->lr_warmup = to.lr_warmup;
    o->train_batch = to.train_batch;
    o->n_eval = to.n_eval;
    o->kill_at = to.kill_at;
    o->seed = to.seed;
    if (to.seed_given && (to.replay_train || o->unlearn_parent)) o->smp.rng = to.seed;
    o->lora_scale = to.lora_scale;
    o->train_lr = to.train_lr;
    o->dpo_beta = to.dpo_beta;
    o->weight_decay = to.weight_decay;
    o->lr_floor = to.lr_floor;
    o->kill_min_rel = to.kill_min_rel;
    o->kill_metric = to.kill_metric;
    o->mp.kv_f32 = to.mp.kv_f32;
    o->mp.rope_base = to.mp.rope_base;
    o->mp.rope_scale = to.mp.rope_scale;
    o->mp.yarn_factor = to.mp.yarn_factor;
    if (!ret && (o->replay_train || o->unlearn_parent)) o->mp.gpu_mode = GPU_OFF;
    for (int i = 0; i < 8; i++) o->eval_spec[i] = to.eval_spec[i];
    return ret;
}

// R17.9 step 4: a segment replay's verdict. Every checkpoint the segment wrote
// (steps A+1..B, every K steps as the record's run wrote them) against the
// record's entry for that step, adapter and .optim bytes by sha256; then the
// replay's files go.
static int replay_segment_verdict(cli_run *rt, const cli_replay *rp, int trc) {
    int rc = trc, want = 0, got = 0;
    for (int i = 0; i < rp->seg_n; i++)
        if (rp->seg_ck[i].step > rp->seg_a && rp->seg_ck[i].step <= rp->seg_b) want++;
    for (int i = 0; rc == 0 && i < rt->n_ckpt; i++) {
        const struct train_ckpt *c = &rt->ckpt[i];
        if (c->step <= rp->seg_a || c->step > rp->seg_b) continue;
        int j = 0;
        while (j < rp->seg_n && rp->seg_ck[j].step != c->step) j++;
        char field[64];
        if (j == rp->seg_n) {
            snprintf(field, sizeof field, "checkpoint step %d", c->step);
            replay_fail(&rc, field, "a step the record names", "an extra checkpoint");
        } else if (strcmp(c->adapter, rp->seg_ck[j].adapter) != 0) {
            snprintf(field, sizeof field, "checkpoints[step %d].adapter_sha256", c->step);
            replay_fail(&rc, field, rp->seg_ck[j].adapter, c->adapter);
        } else if (strcmp(c->optim, rp->seg_ck[j].optim) != 0) {
            snprintf(field, sizeof field, "checkpoints[step %d].optim_sha256", c->step);
            replay_fail(&rc, field, rp->seg_ck[j].optim, c->optim);
        } else {
            got++;
        }
    }
    for (int i = 0; i < rt->n_ckpt; i++) {
        char p[4200];
        snprintf(p, sizeof p, "%s.step-%05d", rp->tmp_out, rt->ckpt[i].step);
        plat_remove(p);
        snprintf(p, sizeof p, "%s.step-%05d.optim", rp->tmp_out, rt->ckpt[i].step);
        plat_remove(p);
    }
    char p[4200];
    snprintf(p, sizeof p, "%s.optim", rp->tmp_out);
    plat_remove(p);
    plat_remove(rp->tmp_out);
    free(rt->ckpt);
    rt->ckpt = NULL;
    rt->n_ckpt = rt->cap_ckpt = 0;
    if (rc == 0 && got != want) {
        char wb[32], gb[32];
        snprintf(wb, sizeof wb, "%d", want);
        snprintf(gb, sizeof gb, "%d", got);
        replay_fail(&rc, "checkpoints in the segment", wb, gb);
    }
    if (rc != 0) return rc;
    printf("VERIFIED segment %d..%d: steps %d to %d, %d checkpoint%s, adapter and optimizer state byte for byte\n",
           rp->seg_a, rp->seg_b, rp->seg_a + 1, rp->seg_b, got, got == 1 ? "" : "s");
    return 0;
}

static int run_replay_train(cli_opts *o, cli_run *rt, const cli_replay *rp,
                            int tmpl_override, const char *load_path) {
    int rc = 0;
    int wctx = o->train_ctx < rt->m.n_ctx ? o->train_ctx : rt->m.n_ctx;
    if (wctx != rp->want_ctx) {
        char wb[32], gb[32];
        snprintf(wb, sizeof wb, "%d", rp->want_ctx);
        snprintf(gb, sizeof gb, "%d", wctx);
        replay_fail(&rc, "ctx", wb, gb);
        return rc;
    }
    int tmpl = tmpl_override >= 0 ? tmpl_override
             : template_detect(gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL), &rt->tok);
    int eot_id = train_eot_id(&rt->tok, tmpl);
    if (eot_id != rp->want_eot_id) {
        char wb[32], gb[32];
        snprintf(wb, sizeof wb, "%d", rp->want_eot_id);
        snprintf(gb, sizeof gb, "%d", eot_id);
        replay_fail(&rc, "eot_id", wb, gb);
        return rc;
    }
    if (rp->want_t3_exact) {
        char gaps[128] = "";
        if (!model_canon_gaps(&rt->m, gaps, sizeof gaps) || gaps[0] != '\0' ||
            rt->m.n_expert != 0 || train_has_recurrent(&rt->m)) {
            replay_fail(&rc, "determinism", "dense CE model with empty canon_gaps",
                        gaps[0] ? gaps : "non-dense-ce");
            return rc;
        }
    }
    if (!rp->is_full) {
        float eff_alpha = rt->m.lora ? rt->m.lora_alpha : 2.0f * (float)o->lora_rank;
        if (fabsf(eff_alpha - rp->want_alpha) > 1e-4f) {
            char wb[32], gb[32];
            snprintf(wb, sizeof wb, "%g", (double)rp->want_alpha);
            snprintf(gb, sizeof gb, "%g", (double)eff_alpha);
            replay_fail(&rc, "alpha", wb, gb);
            return rc;
        }
    }
    int trc = run_train(o, rt, tmpl_override, load_path);
    if (rp->segment) return replay_segment_verdict(rt, rp, trc);
    if (trc != 0) {
        plat_remove(rp->tmp_out);
        return trc;
    }
    char got_sha[65] = "";
    bool hok = envelope_file_sha256(rp->tmp_out, got_sha);
    plat_remove(rp->tmp_out);
    if (!hok) {
        fprintf(stderr, "error: cannot hash replayed output\n");
        return 1;
    }
    if (strcmp(got_sha, rp->want_out_sha) != 0) {
        replay_fail(&rc, rp->is_full ? "variant.sha256" : "adapter.sha256",
                    rp->want_out_sha, got_sha);
        // R6.137: beside the mismatch, the C library identities of record and
        // host when they differ, or what is not recorded. Never a gate: the
        // exit code does not move. The line is escaped where it is built.
        if (rp->platform_line[0])
            printf("POSSIBLE CAUSE platform.libc: %s\n", rp->platform_line);
        return rc;
    }
    fputs("VERIFIED ", stdout);
    envelope_print_safe(stdout, rp->want_out_path, 0, "?", false);
    printf(" sha256 %s\n", got_sha);
    // R6.137: the same facts on stderr when both identities are known and
    // differ. The verdict line stays byte-for-byte the same as before.
    if (rp->platform_verdict == TRAIN_PLATFORM_DIFFERS)
        fprintf(stderr, "platform.libc: %s\n", rp->platform_line);
    return 0;
}

// A record written before R3.39.2 named the tensor-core MODE in its route
// detail ("tc=promoted" whenever RUNNER_CUDA_TC was unset), not the route: an
// unpromoted model's records said "promoted" with no tensor-core GEMM run. Read
// that word as "not recorded": the detail matches when it equals the replay's
// with the tc token alone set aside, and the replay's token is the default's
// own ("taken" or "off"). Every other token still has to match.
static bool route_detail_pre_tc_match(const char *rd, const char *nd) {
    const char *rp = strstr(rd, "tc=promoted");
    if (!rp || (rp != rd && rp[-1] != ' ')) return false;
    const char *np = strstr(nd, " tc=");
    np = np ? np + 1 : (strncmp(nd, "tc=", 3) ? NULL : nd);
    if (!np || (strncmp(np, "tc=taken", 8) && strncmp(np, "tc=off", 6))) return false;
    size_t rl = (size_t)(rp - rd), nl = (size_t)(np - nd);
    if (rl != nl || strncmp(rd, nd, rl)) return false;
    const char *rr = rp + strlen("tc=promoted"), *nr = np + strcspn(np, " +");
    // the NVFP4 suffix (tc=promoted+nvfp4) belongs to the token
    if (*rr == '+') rr += strcspn(rr, " ");
    if (*nr == '+') nr += strcspn(nr, " ");
    return strcmp(rr, nr) == 0;
}

// ---- notarized inference: the replay
// A served turn cut by a stop sequence, replayed: the server matches stop
// strings on visible text after the thinking-tag splitter (from
// serve.reasoning_open) and stops on the completing token; the replay runs the
// same splitter and stops on the same first match, so a record cut anywhere else
// replays DIVERGED. Ids in token_ids stop the engine, as served.
typedef struct {
    outcap_t   *cap;
    engine     *e;
    think_split ts;
    const char *strs[4];
    int         n_strs;
    size_t      max_len;
    outcap_t    vis;      // the visible text so far
    bool        stopped;
} replay_stop;

static int replay_stop_visible(void *ud, int reasoning, const char *bytes, int n) {
    replay_stop *r = ud;
    // the tail a constrained document is closed with after the cut is the
    // server's, not the model's, and is never matched (stop_feed)
    if (reasoning || n <= 0 || (r->e && r->e->constraint_closing)) return 0;
    if (r->stopped) return 1;
    size_t from = r->vis.n >= r->max_len ? r->vis.n - r->max_len + 1 : 0;
    outcap_cb(&r->vis, bytes, n);
    if (r->vis.failed) return 1;
    // the earliest match, as stop_feed finds it: nothing before this call
    // matched, so a match ends in these bytes and starts no earlier than from
    for (size_t i = from; i < r->vis.n; i++)
        for (int k = 0; k < r->n_strs; k++) {
            size_t len = strlen(r->strs[k]);
            if (i + len <= r->vis.n && !memcmp(r->vis.buf + i, r->strs[k], len)) {
                // the constraint validator saw the dropped bytes; it is told,
                // as served, so the closing tail continues the same document
                if (r->e) engine_constraint_truncate(r->e, (int)(r->vis.n - i));
                r->stopped = true;
                return 1;
            }
        }
    return 0;
}

static int replay_stop_cb(void *ud, const char *bytes, int n) {
    replay_stop *r = ud;
    outcap_cb(r->cap, bytes, n);
    return think_feed(&r->ts, bytes, n, replay_stop_visible, r);
}

// The record's stop constraint, read for the replay: false with the reason in
// why when it is malformed or the record cannot say where the turn began.
static bool replay_stop_read(jv *rec, const model_t *m, bool constrained, replay_stop *r,
                             int ids[16], int *n_ids, char *why, size_t cap) {
    jv *cons = jv_get(rec, "constraints");
    jv *stop = NULL;
    for (int i = 0; cons && cons->type == J_ARR && i < cons->n; i++)
        if (!strcmp(jv_str(jv_get(cons->items[i], "kind"), ""), "stop"))
            stop = cons->items[i];
    *n_ids = 0;
    if (!stop) return true;
    jv *seq = jv_get(stop, "sequences"), *tid = jv_get(stop, "token_ids");
    if (!seq || seq->type != J_ARR || seq->n > 4 ||
        (tid && (tid->type != J_ARR || tid->n > 16))) {
        snprintf(why, cap, "malformed stop constraint");
        return false;
    }
    for (int i = 0; i < seq->n; i++) {
        jv *it = seq->items[i];
        if (!it || it->type != J_STR || !it->str[0]) {
            snprintf(why, cap, "malformed stop constraint");
            return false;
        }
        r->strs[r->n_strs++] = it->str;
        size_t len = strlen(it->str);
        if (len > r->max_len) r->max_len = len;
    }
    for (int i = 0; tid && i < tid->n; i++) {
        int32_t id;
        if (!record_token(tid->items[i], m->n_vocab, &id)) {
            snprintf(why, cap, "malformed stop constraint");
            return false;
        }
        ids[(*n_ids)++] = id;
    }
    // where the splitter starts: a chat turn on a model with thinking tags
    // needs the record to say, and records before R1.1.3.2 do not
    bool chat = strcmp(jv_str(jv_get(jv_get(rec, "config"), "template"), "raw"), "raw") != 0;
    jv *ro = jv_get(jv_get(rec, "serve"), "reasoning_open");
    if (ro && ro->type != J_BOOL) {
        snprintf(why, cap, "malformed serve.reasoning_open");
        return false;
    }
    bool open = ro && ro->b;
    if (!ro && chat && (m->think_open || m->split_open)) {
        snprintf(why, cap, "the output was cut by a stop sequence on a model with "
                 "thinking tags, and the record does not say whether the turn "
                 "began in reasoning (serve.reasoning_open, written since R1.1.3.2), "
                 "so a replay cannot match the stop where the server did");
        return false;
    }
    if (open) think_init_reasoning(&r->ts, m->think_open, m->think_close);
    else if (think_split_is_control(m->think_open, m->split_open, chat, constrained))
        // the server's chat turn split a control-token pair (R2.15)
        think_init(&r->ts, m->split_open, m->split_close);
    else      think_init(&r->ts, chat ? m->think_open : NULL, m->think_close);
    think_trim_newlines(&r->ts, m->think_trim_nl);
    return true;
}

// R1.1.3.3: a served turn under a reasoning budget or the loop guard,
// replayed. Both end a reasoning turn by a forced close (think_arm_close):
// the request's sentence as tokens, then the close token, written into the
// turn without sampling. The record carries the budget, the sentence's ids
// and the guard's settings; installed on the replay's engine as
// completion_apply installs them, the engine closes the turn where the
// server's did, or the replay diverges. False with the reason in why.
static bool record_whole(jv *v, int lo, int hi, int *out) {
    double d = jv_num(v, -1);
    if (!v || v->type != J_NUM || d < lo || d > hi || d != (double)(int)d) return false;
    *out = (int)d;
    return true;
}

static bool replay_has_kind(jv *rec, const char *kind) {
    jv *cons = jv_get(rec, "constraints");
    for (int i = 0; cons && cons->type == J_ARR && i < cons->n; i++)
        if (!strcmp(jv_str(jv_get(cons->items[i], "kind"), ""), kind)) return true;
    return false;
}

static bool replay_think_read(jv *rec, engine *e, char *why, size_t cap) {
    jv *cons = jv_get(rec, "constraints");
    jv *budget = NULL, *guard = NULL;
    for (int i = 0; cons && cons->type == J_ARR && i < cons->n; i++) {
        const char *kind = jv_str(jv_get(cons->items[i], "kind"), "");
        if (!strcmp(kind, "reasoning_budget")) budget = cons->items[i];
        else if (!strcmp(kind, "loop_guard")) guard = cons->items[i];
    }
    if (!budget && !guard) return true;
    const model_t *m = e->m;
    if (budget) {
        int tokens;
        jv *msg = jv_get(budget, "message_tokens");
        if (!record_whole(jv_get(budget, "tokens"), 1, INT_MAX, &tokens) ||
            (msg && (msg->type != J_ARR || msg->n > THINK_FORCE_MAX - 1))) {
            snprintf(why, cap, "malformed reasoning_budget constraint");
            return false;
        }
        if (!msg) {
            snprintf(why, cap, "the output ran under a reasoning budget, and the "
                     "record does not carry the sentence its forced close writes "
                     "(message_tokens, written since R1.1.3.3), so a replay cannot "
                     "close the turn as the server did");
            return false;
        }
        if (e->think_end_id < 0) {
            snprintf(why, cap, "the record ran under a reasoning budget, which "
                     "needs a model whose reasoning turn ends on a single token; "
                     "this model declares none");
            return false;
        }
        for (int i = 0; i < msg->n; i++)
            if (!record_token(msg->items[i], m->n_vocab, &e->think_msg[i])) {
                snprintf(why, cap, "malformed reasoning_budget constraint");
                return false;
            }
        e->think_budget = tokens;
        e->think_msg_n = msg->n;
    }
    if (guard) {
        int span, reps, win, closes;
        jv *all = jv_get(guard, "everywhere");
        if (!jv_get(guard, "span")) {
            snprintf(why, cap, "the output ran under the loop guard, and the record "
                     "does not carry its settings (span, repeats, window, max_closes, "
                     "everywhere, written since R1.1.3.3), so a replay cannot run it");
            return false;
        }
        if (!record_whole(jv_get(guard, "span"), 2, 128, &span) ||
            !record_whole(jv_get(guard, "repeats"), 2, 16, &reps) ||
            !record_whole(jv_get(guard, "window"), 16, 4096, &win) ||
            !record_whole(jv_get(guard, "max_closes"), 1, 16, &closes) ||
            !all || all->type != J_BOOL || span * reps > win ||
            (!all->b && (!m->think_open || !m->think_close))) {
            snprintf(why, cap, "malformed loop_guard constraint");
            return false;
        }
        e->loop_guard = true;
        e->loop_all = all->b;
        e->loop_span = span;
        e->loop_repeats = reps;
        e->loop_window = win;
        e->loop_max_closes = closes;
    }
    // a raw completion can resume an open reasoning turn; the server primes
    // the budget and the guard from the prompt text (engine_think_prime)
    e->think_on = false;
    engine_think_prime(e, jv_str(jv_get(jv_get(rec, "prompt"), "text"), NULL));
    return true;
}

// R3.72: the replay of a tiled turn's recorded decode steps. A listed position
// decodes as column 0 of a microbatch of its recorded width, every other column
// a stand-in instance of the same file decoding the prompt's first token at
// position 0 (content-free, like padding: nothing of another client's turn is
// in a receipt, and the placement read found a column's tiled result the same
// whatever its neighbours hold). A position the schedule does not list decodes
// solo, as the identity route gave it its solo bits.
typedef struct {
    const micro_sched *sched;
    model_t *sx;   // the stand-ins
    int n_sx;
    model_batch *mb;
    int32_t tok0;
    int at;        // micro_sched_width_at's cursor
} replay_micro;

static void replay_micro_close(replay_micro *r) {
    model_batch_free(r->mb);
    for (int i = 0; i < r->n_sx; i++) model_free(&r->sx[i]);
    free(r->sx);
    memset(r, 0, sizeof *r);
}

static bool replay_micro_open(replay_micro *r, const micro_sched *s, cli_run *rt,
                              const cli_opts *o, const char *load_path, char *why, size_t cap) {
    int w = 0;
    for (int i = 0; i < s->n; i++)
        if (s->run[i].width > w) w = s->run[i].width;
    r->sched = s;
    r->tok0 = rt->toks[0];
    // Memory, before anything loads. Creating the microbatch maps the turn's
    // whole KV cache at its context (measured on an Apple M1, SmolLM2-1.7B Q8_0
    // at -c 4096: +772 MB at width 2, +794 MB at width 8; the KV formula gives
    // 805 MB), and each stand-in adds a few MB (16 MB budgeted). A machine that
    // cannot hold that is told so with the numbers, under the headroom Metal's
    // own KV growth keeps (a sixteenth), rather than swapping or failing
    // mid-load. RUNNER_TEST_RAM_AVAILABLE_MB lowers the figure for a test.
    uint64_t kv = 0;
    for (int l = 0; l < rt->m.n_layer; l++)
        kv += (uint64_t)model_kv_row_bytes_sum(&rt->m, l) * (uint64_t)model_kv_rows(&rt->m, l);
    uint64_t need = kv + (uint64_t)(w - 1) * (16ull << 20);
    uint64_t have = plat_ram_available_bytes();
    const char *seam = getenv("RUNNER_TEST_RAM_AVAILABLE_MB");
    if (seam && *seam) {
        uint64_t v = (uint64_t)strtoull(seam, NULL, 10) << 20;
        if (v < have) {
            fprintf(stderr, "test seam: RUNNER_TEST_RAM_AVAILABLE_MB=%s in place of the measured "
                    "available RAM (%llu MB)\n", seam, (unsigned long long)(have >> 20));
            have = v;
        }
    }
    if (have && need + have / 16 > have) {
        snprintf(why, cap, "the %d-wide microbatch maps the turn's whole %d-token KV cache: %.2f GB "
                 "with its %d stand-ins, and %.2f GB of RAM is available", w, rt->m.n_ctx,
                 need / 1e9, w - 1, have / 1e9);
        return false;
    }
    r->sx = calloc((size_t)w - 1, sizeof(model_t));
    if (!r->sx) {
        snprintf(why, cap, "out of memory for %d stand-ins", w - 1);
        return false;
    }
    // the replay's own parameters: the backend batches only instances of one
    // KV geometry (a smaller context is declined), so a stand-in holds the
    // turn's context although it only ever decodes position 0
    model_t *seqs[MODEL_BATCH_MAX] = { &rt->m };
    model_params sib_mp = o->mp;
    sib_mp.vram_sibling_slot = true;
    for (int i = 0; i < w - 1; i++) {
        if (!model_load(&r->sx[i], load_path, &sib_mp)) {
            snprintf(why, cap, "cannot load stand-in %d of %d for the %d-wide microbatch", i + 1, w - 1, w);
            return false;
        }
        r->n_sx++;
        seqs[1 + i] = &r->sx[i];
    }
    r->mb = model_batch_create(seqs, w);
    if (!model_batch_engaged(r->mb)) {
        snprintf(why, cap, "the backend declined a %d-wide microbatch for this model", w);
        return false;
    }
    return true;
}

static float *replay_micro_fwd(void *ud, model_t *m, int32_t tok, int pos) {
    replay_micro *r = ud;
    int w = micro_sched_width_at(r->sched, pos, &r->at);
    if (!w) return model_forward(m, tok, pos);
    int idx[MODEL_BATCH_MAX], bpos[MODEL_BATCH_MAX];
    int32_t btok[MODEL_BATCH_MAX];
    float *out[MODEL_BATCH_MAX];
    for (int c = 0; c < w; c++) {
        idx[c] = c;
        btok[c] = c ? r->tok0 : tok;
        bpos[c] = c ? 0 : pos;
    }
    return model_batch_decode(r->mb, idx, btok, bpos, w, out) ? out[0] : NULL;
}

// R4.48.32: strict MAJOR.MINOR.PATCH <= (1, 22, 0). Every released Inkling 2
// build through 1.22.0 ran f32 K/V only and stamped profile.kv as "f16"
// (model_t's zero-initialized default). Unparseable or post-1.22.0 versions
// return false so --verify stays strict.
static bool runner_ver_le_1_22_0(const char *s) {
    if (!s || !*s) return false;
    unsigned long v[3] = { 0, 0, 0 };
    const char *p = s;
    for (int i = 0; i < 3; i++) {
        if (*p < '0' || *p > '9') return false;
        char *end = NULL;
        v[i] = strtoul(p, &end, 10);
        if (end == p || v[i] > 999999ul) return false;
        if (i < 2) {
            if (*end != '.') return false;
            p = end + 1;
        } else if (*end != '\0') {
            return false;
        }
    }
    if (v[0] != 1) return v[0] < 1;
    if (v[1] != 22) return v[1] < 22;
    return v[2] == 0;
}

static int run_verify_replay(cli_opts *o, cli_run *rt, cli_verify *vr, const char *load_path) {
    jv *vm = jv_get(vr->rec, "model"), *va = jv_get(vr->rec, "adapter");
    jv *vprof = jv_get(vr->rec, "profile");
    int expected_ctx = -1, expected_batch = -1, expected_threads = -1;
    jv_int(jv_get(vprof, "ctx"), &expected_ctx);
    jv_int(jv_get(vprof, "batch"), &expected_batch);
    jv_int(jv_get(vprof, "threads"), &expected_threads);
    bool expected_gpu = jv_bool(jv_get(vprof, "gpu"), false);
    bool expected_q8 = strcmp(jv_str(jv_get(vprof, "kv"), ""), "q8") == 0;
    bool expected_fp4 = strcmp(jv_str(jv_get(vprof, "kv"), ""), "fp4") == 0;
    bool expected_split = strcmp(jv_str(jv_get(vprof, "kv"), ""), "k8v4") == 0;
    bool expected_f32 = strcmp(jv_str(jv_get(vprof, "kv"), ""), "f32") == 0;
    // R4.48.32: accept legacy profile.kv="f16" as Inkling 2's f32 cache only
    // when the receipt's runner version is <= 1.22.0.
    if (rt->m.ink2 && !expected_q8 && !expected_fp4 && !expected_split &&
        !expected_f32 && runner_ver_le_1_22_0(jv_str(jv_get(vr->rec, "runner"), NULL)))
        expected_f32 = true;
    jv *expected_layers_v = jv_get(vprof, "gpu_layers");
    int expected_layers = -1;
    jv_int(expected_layers_v, &expected_layers);
    // a CUDA replay must run at the record's prompt window (64 for a record
    // that predates the field); other backends have no such window and replay
    // a CUDA record at the token tier, so they do not check it
    jv *expected_window_v = jv_get(vprof, "gpu_window");
    int expected_window = 64;
    if (expected_window_v && !jv_int(expected_window_v, &expected_window))
        expected_window = -1;
    if (rt->m.kimi && model_kimi_async_unverifiable(&rt->m)) {
        fprintf(stderr, "UNVERIFIABLE: RUNNER_KIMI_ASYNC_IO=1 alters cold-expert substitution timing; "
                        "replay is non-deterministic\n");
        jv_free(vr->rec);
        return 3;
    }
    int got_window = gpu_prompt_window(&rt->m);
    if (rt->m.n_ctx != expected_ctx || rt->m.n_batch != expected_batch ||
        tpool_size(rt->m.tp) != expected_threads || rt->m.kv_q8 != expected_q8 ||
        rt->m.kv_fp4 != expected_fp4 || rt->m.kv_split != expected_split ||
        rt->m.kv_f32 != expected_f32 ||
        model_uses_gpu(&rt->m) != expected_gpu ||
        (expected_layers_v && model_gpu_layer_count(&rt->m) != expected_layers) ||
        (got_window > 0 && got_window != expected_window) ||
        (got_window > 0 && gpu_route_active(&rt->m) != vr->route)) {
        fprintf(stderr, "UNVERIFIABLE: runtime could not reproduce the "
                "recorded execution profile\n");
        jv_free(vr->rec);
        return 3;
    }
    char sha[65] = "";
    envelope_file_sha256(load_path, sha);
    if (strcmp(sha, jv_str(jv_get(vm, "sha256"), "")) != 0) {
        // named by both sides: the file loaded and the model the record names
        fprintf(stderr, "UNVERIFIABLE: model %s sha256 %s does not match the "
                "record's %s sha256 %s\n", load_path, sha, receipt_file_name(vm),
                jv_str(jv_get(vm, "sha256"), "?"));
        jv_free(vr->rec);
        return 3;
    }
    if (va && va->type != J_NULL) {
        if (!o->lora_path) {
            fprintf(stderr, "UNVERIFIABLE: the record used an adapter "
                    "(sha %s) — pass it with --lora\n",
                    jv_str(jv_get(va, "sha256"), "?"));
            jv_free(vr->rec);
            return 3;
        }
        char asha[65] = "";
        envelope_file_sha256(o->lora_path, asha);
        if (strcmp(asha, jv_str(jv_get(va, "sha256"), "")) != 0) {
            fprintf(stderr, "UNVERIFIABLE: --lora sha256 does not match "
                    "the record's adapter\n");
            jv_free(vr->rec);
            return 3;
        }
    } else if (o->lora_path) {
        fprintf(stderr, "UNVERIFIABLE: --lora given but the record ran "
                "without an adapter\n");
        jv_free(vr->rec);
        return 3;
    }
    jv *jp = jv_get(jv_get(vr->rec, "prompt"), "tokens");
    jv *vout = jv_get(vr->rec, "output");
    jv *jo = jv_get(vout, "tokens");
    const char *expected_text = jv_str(jv_get(vout, "text"), NULL);
    jv *expected_hex_v = jv_get(vout, "bytes_hex");
    const char *expected_hex = NULL;
    size_t expected_bytes_n = 0;
    bool has_exact_bytes = expected_hex_v != NULL;
    if (!jp || jp->type != J_ARR || !jo || jo->type != J_ARR ||
        !expected_text || jp->n < 1 || jp->n >= rt->m.n_ctx ||
        (size_t)jp->n >= rt->tok_cap) {
        fprintf(stderr, "UNVERIFIABLE: malformed token arrays\n");
        jv_free(vr->rec);
        return 3;
    }
    if (has_exact_bytes &&
        !record_hex(expected_hex_v, &expected_hex, &expected_bytes_n)) {
        fprintf(stderr, "UNVERIFIABLE: malformed output.bytes_hex\n");
        jv_free(vr->rec);
        return 3;
    }
    for (int i = 0; i < jp->n; i++) {
        if (!record_token(jp->items[i], rt->m.n_vocab, &rt->toks[i])) {
            fprintf(stderr, "UNVERIFIABLE: invalid prompt token at %d\n",
                    i);
            jv_free(vr->rec);
            return 3;
        }
    }
    for (int i = 0; i < jo->n; i++) {
        int32_t ignored;
        if (!record_token(jo->items[i], rt->m.n_vocab, &ignored)) {
            fprintf(stderr, "UNVERIFIABLE: invalid output token at %d\n",
                    i);
            jv_free(vr->rec);
            return 3;
        }
    }
    // The serving template can supply thinking tags the model lacks. Bind it
    // before resetting the constraint phase, just as server slot setup does.
    int vtmpl = -1;
    if (jv_get(vr->rec, "serve")) {
        const char *name = jv_str(jv_get(jv_get(vr->rec, "config"), "template"), "");
        vtmpl = template_from_name(name);
        if (strcmp(name, "raw") && vtmpl < 0) {
            fprintf(stderr, "UNVERIFIABLE: unknown served template: %s\n", name);
            jv_free(vr->rec);
            return 3;
        }
        if (vtmpl >= 0) {
            template_bind_think_tags(vtmpl, &rt->m.think_open, &rt->m.think_close);
            template_bind_tokenizer(vtmpl, &rt->tok);
            template_bind_split_tags(vtmpl, &rt->tok, rt->m.think_open,
                                     &rt->m.split_open, &rt->m.split_close);
            engine_bind_think_tokens(&rt->e);
        }
    }
    jv *vserve = jv_get(vr->rec, "serve");
    jv *cons = jv_get(vr->rec, "constraints");
    for (int i = 0; cons && i < cons->n; i++) {
        jv *shape = cons->items[i];
        if (strcmp(jv_str(jv_get(shape, "kind"), ""), "tools")) continue;
        jv *ro = jv_get(vserve, "reasoning_open");
        if (!ro || ro->type != J_BOOL) {
            fprintf(stderr, "UNVERIFIABLE: tools constraint needs serve.reasoning_open\n");
            jv_free(vr->rec);
            return 3;
        }
        char why[512] = "cannot read tool turn's response schema";
        jv *final = NULL;
        if (o->schema_file) {
            size_t len = 0;
            char *text = plat_read_file(o->schema_file, MAX_INPUT_FILE, &len);
            if (text) final = json_parse(text, len);
            free(text);
        }
        bool ok = (!o->schema_file || final) && completion_replay_tools(
            &rt->e, shape, final, why, sizeof why);
        jv_free(final);
        if (!ok) {
            fprintf(stderr, "UNVERIFIABLE: %s\n", why);
            jv_free(vr->rec);
            return 3;
        }
    }
    replay_micro rmx = {0};
    if (vr->micro) {
        char why[256];
        if (!replay_micro_open(&rmx, vr->micro, rt, o, load_path, why, sizeof why)) {
            fprintf(stderr, "UNVERIFIABLE: tiled microbatch arithmetic: %s\n", why);
            replay_micro_close(&rmx);
            jv_free(vr->rec);
            return 3;
        }
        rt->e.step_fwd = replay_micro_fwd;
        rt->e.step_fwd_ud = &rmx;
        fprintf(stderr, "verify: %d tiled run%s replay beside %d stand-ins\n", vr->micro->n,
                vr->micro->n == 1 ? "" : "s", rmx.n_sx);
    }
    engine_reset(&rt->e);
    double vt0 = now_s();
    float *logits = engine_feed(&rt->e, rt->toks, jp->n);
    if (!logits) {
        if (cli_fwd_fault(&rt->e)) fprintf(stderr, "UNVERIFIABLE: the prompt's forward %s\n", cli_fwd_fault(&rt->e));
        else fprintf(stderr, "UNVERIFIABLE: prompt exceeds context\n");
        rt->e.step_fwd = NULL;
        replay_micro_close(&rmx);
        jv_free(vr->rec);
        return 3;
    }
    double gt = 0;
    outcap_t replay_out = {0};
    replay_stop rs = { .cap = &replay_out, .e = &rt->e };
    int stop_ids[16], n_stop_ids = 0;
    {
        char why[512];
        if (!replay_stop_read(vr->rec, &rt->m, rt->e.schema || rt->e.json_mode, &rs,
                              stop_ids, &n_stop_ids, why, sizeof why)) {
            fprintf(stderr, "UNVERIFIABLE: %s\n", why);
            think_free(&rs.ts);
            jv_free(vr->rec);
            return 3;
        }
    }
    // A served chat turn on a model with thinking tags starts where run_completion
    // started it: in the reasoning block when its prompt opened one
    // (engine_think_started), and, under a JSON constraint, with the reasoning
    // bytes forwarded to the output beside the document (emit_think_prelude,
    // completion.c). Without either the replay held the grammar from the first
    // token, or kept the payload only, and a served schema turn on such a
    // model replayed DIVERGED at its first token or byte.
    {
        char why[512];
        if (!replay_think_read(vr->rec, &rt->e, why, sizeof why)) {
            fprintf(stderr, "UNVERIFIABLE: %s\n", why);
            think_free(&rs.ts);
            jv_free(vr->rec);
            return 3;
        }
    }
    bool vchat = strcmp(jv_str(jv_get(jv_get(vr->rec, "config"), "template"), "raw"), "raw") != 0;
    if (vserve && vchat && rt->m.think_open && !rt->e.constraint_includes_prelude)
        rt->e.emit_think_prelude = true;
    // the server's chat turn spelled a control-token think pair (R2.15): the
    // replay decodes the same bytes, or every such turn would read MISMATCH
    rt->e.spell_think = vserve && think_split_is_control(rt->m.think_open, rt->m.split_open,
                                                         vchat, rt->e.schema || rt->e.json_mode);
    // The receipt carries only the ids that turn spelled for its parsers.
    // Preserve the implicit Inkling rule for receipts that predate the field.
    jv *spell_ids = jv_get(vserve, "spell_ids");
    if (spell_ids) {
        int cap = (int)(sizeof rt->e.spell_ids / sizeof *rt->e.spell_ids);
        bool valid = vchat && !rt->e.schema && !rt->e.json_mode &&
                     spell_ids->type == J_ARR && spell_ids->n <= cap;
        for (int i = 0; valid && i < spell_ids->n; i++) {
            int32_t id;
            valid = record_token(spell_ids->items[i], rt->m.n_vocab, &id) &&
                    tok_is_control(&rt->tok, id);
            if (valid) rt->e.spell_ids[rt->e.n_spell++] = id;
        }
        if (!valid) {
            fprintf(stderr, "UNVERIFIABLE: malformed serve.spell_ids\n");
            think_free(&rs.ts);
            jv_free(vr->rec);
            return 3;
        }
    } else if (vserve && vchat && vtmpl == TMPL_INKLING2 && !rt->e.schema && !rt->e.json_mode)
        rt->e.n_spell = template_inkling_spell_ids(
            &rt->tok, rt->e.spell_ids,
            (int)(sizeof rt->e.spell_ids / sizeof *rt->e.spell_ids),
            replay_has_kind(vr->rec, "tools"));
    // the served completions turn spelled its control tokens (special_tokens):
    // the replay decodes the same bytes, and a stop string matches where it did
    rt->e.render_special = vserve && replay_has_kind(vr->rec, "special_tokens");
    if (jv_bool(jv_get(vserve, "reasoning_open"), false)) {
        if (rt->e.constraint_includes_prelude) {
            rt->e.think_on = true;
            rt->e.think_open_match = rt->e.think_close_match = 0;
        } else {
            engine_think_started(&rt->e);
        }
    }
    bool stop_on = rs.n_strs > 0 || n_stop_ids > 0;
    rt->e.spec_governor_off = true;
    engine_set_request_stops(&rt->e, stop_ids, n_stop_ids);
    int n_gen = stop_on
              ? engine_generate(&rt->e, logits, o->n_predict, replay_stop_cb, &rs, &gt)
              : engine_generate(&rt->e, logits, o->n_predict, outcap_cb, &replay_out, &gt);
    engine_set_request_stops(&rt->e, NULL, 0);
    // R3.72: the replay's own schedule (model_batch_decode records it as the
    // served one was) against the record's: equal only if the tiles ran at
    // every recorded step at its width, and nowhere else
    bool micro_same = !vr->micro || micro_sched_equal(vr->micro, rt->m.micro_steps);
    int micro_runs = rt->m.micro_steps ? rt->m.micro_steps->n : 0;
    rt->e.step_fwd = NULL;
    rt->e.step_fwd_ud = NULL;
    replay_micro_close(&rmx);
    think_free(&rs.ts);
    free(rs.vis.buf);
    if (rs.vis.failed) replay_out.failed = true;
    if (replay_out.failed) {
        fprintf(stderr, "UNVERIFIABLE: out of memory capturing replay\n");
        free(replay_out.buf); jv_free(vr->rec);
        return 3;
    }
    if (cli_fwd_fault(&rt->e)) {
        // a failed forward cut the replay short: that says nothing about the record
        fprintf(stderr, "UNVERIFIABLE: the replay stopped after %d token%s: %s\n",
                n_gen, n_gen == 1 ? "" : "s", cli_gen_fault(&rt->e));
        free(replay_out.buf); jv_free(vr->rec);
        return 3;
    }
    (void)vt0;
    // R1.18: the route the record ran (profile.route) against the replay's.
    // On the same backend it must match, as the rest of the profile does; on
    // another backend the replay is a token replay (T2) and the route is
    // reported, not required. A record without one predates the field.
    const char *route_state = "not recorded";
    jv *rroute = jv_get(vprof, "route");
    if (rroute) {
        char rj[MODEL_ROUTE_RECEIPT_CAP];
        model_route_receipt_json(&rt->m, rj, sizeof rj);
        tok_route_append(rj, sizeof rj, &rt->tok);
        jv *now = json_parse(rj, strlen(rj));
        jv *rtr = jv_get(rroute, "tok_repair"), *ntr = jv_get(now, "tok_repair");
        jv *rtt = jv_get(rroute, "tok_repair_total"), *ntt = jv_get(now, "tok_repair_total");
        bool tokrep_match = (!rtr && !ntr);
        int rtt_v = 0, ntt_v = 0;
        if (rtr && ntr && rtr->type == J_ARR && ntr->type == J_ARR && rtr->n == ntr->n &&
            (!rtt == !ntt) &&
            (!rtt || (jv_int(rtt, &rtt_v) && jv_int(ntt, &ntt_v) && rtt_v == ntt_v))) {
            tokrep_match = true;
            for (int i = 0; i < rtr->n; i++) {
                int ri = 0, ni = 0;
                if (!jv_int(rtr->items[i], &ri) || !jv_int(ntr->items[i], &ni) || ri != ni) {
                    tokrep_match = false;
                    break;
                }
            }
        }
        if (!tokrep_match) {
            fprintf(stderr, "UNVERIFIABLE: the replay's tokenizer repair differs from the "
                    "record's profile.route.tok_repair\n");
            jv_free(now);
            free(replay_out.buf); jv_free(vr->rec);
            return 3;
        }
        const char *rb = jv_str(jv_get(rroute, "backend"), ""),
                   *ra = jv_str(jv_get(rroute, "cpu_act"), ""),
                   *rd = jv_str(jv_get(rroute, "backend_detail"), "");
        const char *nb = jv_str(jv_get(now, "backend"), ""),
                   *na = jv_str(jv_get(now, "cpu_act"), ""),
                   *nd = jv_str(jv_get(now, "backend_detail"), "");
        jv *rtct = jv_get(rroute, "tc_types");
        const char *rt_t = rtct ? jv_str(rtct, "") : NULL,
                   *nt_t = jv_str(jv_get(now, "tc_types"), "");
        bool pre_tc = false;
        if (strcmp(rb, nb)) {
            route_state = "other backend";
        } else if (strcmp(ra, na) ||
                   (strcmp(rd, nd) && !(pre_tc = route_detail_pre_tc_match(rd, nd)))) {
            fprintf(stderr, "UNVERIFIABLE: the replay did not take the recorded route: "
                    "recorded %s cpu_act=%s [%s], replay %s cpu_act=%s [%s] (replay "
                    "with the RUNNER_* switches the record ran with)\n",
                    rb, ra, rd, nb, na, nd);
            jv_free(now);
            free(replay_out.buf); jv_free(vr->rec);
            return 3;
        } else if (rt_t && strcmp(rt_t, nt_t)) {
            // a record that names its tensor-core types holds the replay to them
            fprintf(stderr, "UNVERIFIABLE: the replay's tensor-core types differ from the "
                    "record's: recorded [%s], replay [%s] (a promotion, an override, or "
                    "RUNNER_CUDA_TC set differently)\n", rt_t, nt_t);
            jv_free(now);
            free(replay_out.buf); jv_free(vr->rec);
            return 3;
        } else {
            // a record from before R3.39.2 wrote "tc=promoted" for the mode, not
            // the route, and no tc_types: its tensor-core part is not recorded
            route_state = pre_tc || (!rt_t && !strcmp(rb, "cuda"))
                              ? "matched; tensor-core types not recorded (a record from before tc_types)"
                              : "matched";
        }
        jv_free(now);
    }
    if (!micro_same) {
        fprintf(stderr, "UNVERIFIABLE: tiled microbatch arithmetic: the replay ran the tiles in "
                "%d run%s where the record lists %d: the tiles did not run at the recorded steps "
                "on this device\n", micro_runs, micro_runs == 1 ? "" : "s", vr->micro->n);
        free(replay_out.buf); jv_free(vr->rec);
        return 3;
    }
    // tier: same binary = T1 (bit-exact by the gated contract), else
    // T2 (token replay across builds; libm is the known bit blocker)
    char bsha[65] = "";
    char *verify_exe = plat_executable_path();
    if (verify_exe) envelope_file_sha256(verify_exe, bsha);
    free(verify_exe);
    const char *rbsha = jv_str(jv_get(jv_get(vr->rec, "build"),
                                      "binary_sha256"), "");
    const char *tier = (bsha[0] && strcmp(bsha, rbsha) == 0) ? "T1" : "T2";
    int cmp_n = n_gen < jo->n ? n_gen : jo->n;
    int div_at = -1;
    for (int i = 0; i < cmp_n; i++) {
        int rec_tok = -1;
        if (!jv_int(jo->items[i], &rec_tok) || (int32_t)rec_tok != rt->e.hist[jp->n + i]) {
            div_at = i;
            break;
        }
    }
    if (div_at < 0 && n_gen != jo->n) div_at = cmp_n;
    size_t byte_div_at = SIZE_MAX;
    if (div_at < 0 && has_exact_bytes) {
        size_t byte_cmp_n = replay_out.n < expected_bytes_n
                          ? replay_out.n : expected_bytes_n;
        for (size_t i = 0; i < byte_cmp_n; i++) {
            int expected = hex_digit_value(expected_hex[i * 2]) * 16 +
                           hex_digit_value(expected_hex[i * 2 + 1]);
            if ((unsigned char)replay_out.buf[i] != expected) {
                byte_div_at = i;
                break;
            }
        }
        if (byte_div_at == SIZE_MAX && replay_out.n != expected_bytes_n)
            byte_div_at = byte_cmp_n;
    }
    int rc;
    if (div_at < 0 && byte_div_at == SIZE_MAX) {
        printf("{\"schema_version\":\"xyntetik.runner.verify.v1\","
               "\"verdict\":\"VERIFIED\",\"tier\":\"%s\","
               "\"tokens\":%d,\"signed\":%s,\"public_key\":\"%s\","
               "\"prev\":\"%s\",\"route\":\"%s\"}\n", tier, n_gen,
               vr->rsig == RSIG_OK ? "true" : "false", vr->rec_pub, vr->prev,
               route_state);
        fprintf(stderr, "VERIFIED (%s %s): %d output tokens replayed "
                "identically; route %s\n", tier,
                strcmp(tier, "T1") == 0 ? "same-binary"
                                        : "token-replay", n_gen, route_state);
        rc = 0;
    } else if (div_at >= 0) {
        int want = -1;
        if (div_at < jo->n) jv_int(jo->items[div_at], &want);
        int got = div_at < n_gen ? (int)rt->e.hist[jp->n + div_at] : -1;
        printf("{\"schema_version\":\"xyntetik.runner.verify.v1\","
               "\"verdict\":\"DIVERGED\",\"unit\":\"token\","
               "\"at\":%d,"
               "\"expected\":%d,\"got\":%d,\"signed\":%s,"
               "\"public_key\":\"%s\",\"route\":\"%s\"}\n", div_at, want, got,
               vr->rsig == RSIG_OK ? "true" : "false", vr->rec_pub, route_state);
        fprintf(stderr, "DIVERGED at token %d: record has %d, replay "
                "produced %d\n", div_at, want, got);
        rc = 2;
    } else {
        int want = byte_div_at < expected_bytes_n
                 ? hex_digit_value(expected_hex[byte_div_at * 2]) * 16 +
                   hex_digit_value(expected_hex[byte_div_at * 2 + 1]) : -1;
        int got = byte_div_at < replay_out.n
                ? (unsigned char)replay_out.buf[byte_div_at] : -1;
        printf("{\"schema_version\":\"xyntetik.runner.verify.v1\","
               "\"verdict\":\"DIVERGED\",\"unit\":\"byte\","
               "\"at\":%zu,\"expected\":%d,\"got\":%d,\"signed\":%s,"
               "\"public_key\":\"%s\",\"route\":\"%s\"}\n",
               byte_div_at, want, got,
               vr->rsig == RSIG_OK ? "true" : "false", vr->rec_pub, route_state);
        fprintf(stderr, "DIVERGED at output byte %zu: record has %d, "
                "replay produced %d\n", byte_div_at, want, got);
        rc = 2;
    }
    free(replay_out.buf);
    jv_free(vr->rec);
    return rc;
}

static int run_detect_text(cli_opts *o, cli_run *rt, const wm_key *wmk, char *detect_text) {
    // R1.8.2 over a text: tokenized without BOS by the model's own
    // tokenizer, scored from the first position with a full context
    // (the buffer is sized to the encoding: one of the text's byte count
    // plus 16 cut a text of short words at its end and scored the head as
    // the whole, R6.68.77)
    int32_t *dt = NULL;
    int nt = tok_encode_fit(&rt->tok, detect_text, false, TOK_TEXT, 0, &dt);
    int rc = 3;
    if (nt < 0) fprintf(stderr, "error: --detect-watermark: out of memory\n");
    else rc = wm_report(wmk, dt, nt, WM_CONTEXT, "text", NULL);
    free(dt);
    free(detect_text);
    return rc;
}

// One request per line through a server handler, one response per line on
// stdout; a bad line is an {"error":...} object on its line and the exit code
// is 1 at the end. Shared by --decide and --systemone so the two CLI modes
// read and report alike.
typedef int (*jsonl_handler)(cli_run *rt, const jv *req, const char *label,
                             sbuf *out, const char **err);

static int run_jsonl(cli_opts *o, cli_run *rt, const char *path, jsonl_handler h,
                     const char *what) {
    FILE *df = strcmp(path, "-") ? plat_fopen(path, "rb") : stdin;
    if (!df) { fprintf(stderr, "error: cannot open %s\n", path); return 1; }
    size_t cap = 1 << 16, len = 0; char *line = malloc(cap);
    if (!line) { if (df != stdin) fclose(df); return 1; }
    int rc = 0, lineno = 0, c;
    // the file's name, as the server names it (plat_path_base: a Windows
    // path ends its directories with a backslash, and the name taken after
    // the last '/' was then the whole path, R6.68.81)
    // (R19.17.1: a split set by the set's name, as the server names it)
    const char *label = plat_path_base(cli_model_name(rt, o->model_path));
    for (;;) {
        c = fgetc(df);
        if (c != EOF && c != '\n') {
            if (len + 1 >= cap) { cap *= 2; char *nl = realloc(line, cap); if (!nl) { rc = 1; break; } line = nl; }
            line[len++] = (char)c;
            continue;
        }
        if (len > 0) {
            lineno++;
            line[len] = 0;
            jv *req = json_parse(line, len);
            sbuf r = {0};
            const char *derr = NULL;
            int st = req ? h(rt, req, label, &r, &derr) : 400;
            if (!req) derr = "invalid JSON";
            if (st == 200) printf("%s\n", r.s);
            else {
                // the message can carry the caller's own text (a question id)
                sbuf e = {0};
                const char *msg = derr ? derr : what;
                sb_esc(&e, msg, strlen(msg));
                printf("{\"error\":{\"line\":%d,\"status\":%d,\"message\":\"%s\"}}\n",
                       lineno, st, e.s ? e.s : "");
                free(e.s);
                rc = 1;
            }
            fflush(stdout);
            free(r.s);
            if (req) jv_free(req);
            len = 0;
        }
        if (c == EOF) break;
    }
    free(line);
    if (df != stdin) fclose(df);
    return rc;
}

static int decide_line(cli_run *rt, const jv *req, const char *label, sbuf *out,
                       const char **err) {
    return decide_handle(&rt->e, req, label, out, err);
}

static int run_decide(cli_opts *o, cli_run *rt) {
    // Typed decisions (R13.10): the same handler the server route uses
    return run_jsonl(o, rt, o->decide_path, decide_line, "decide failed");
}

static int systemone_line(cli_run *rt, const jv *req, const char *label, sbuf *out,
                          const char **err) {
    (void)label;   // the response echoes the request's own model field
    int st = clef_systemone_handle(&rt->e, req, out, err);
    engine_reset(&rt->e);   // the forward overwrote the KV from position 0
    rt->e.pos = 0;
    return st;
}

static int run_systemone(cli_opts *o, cli_run *rt) {
    // Clef decisions: the same handler as POST /v1/systemone
    return run_jsonl(o, rt, o->systemone_path, systemone_line, "systemone failed");
}

// The n most likely tokens of one row: ids[] and lps[] best first, ties to
// the lower id (the sampler's first-index rule), logprobs against lse.
static void score_top_fill(const float *lg, int nv, float lse, int n, int *ids,
                           float *lps) {
    int k = 0;
    for (int i = 0; i < nv; i++) {
        float v = lg[i];
        if (k == n && !(v > lps[n - 1])) continue;
        int j = k < n ? k++ : n - 1;
        while (j > 0 && v > lps[j - 1]) { lps[j] = lps[j - 1]; ids[j] = ids[j - 1]; j--; }
        lps[j] = v;
        ids[j] = i;
    }
    for (int j = 0; j < k; j++) lps[j] -= lse;
}

// --score-ids: the ids of a JSON array file into toks[cap], each a token of
// this vocabulary; the count, or -1 with the reason printed. `head` > 0 reads
// the file's first `head` ids only (--score-tokens), so a long file can be
// scored in part at a short context.
static int score_ids_read(const char *path, int32_t *toks, size_t cap, int n_vocab, int head) {
    size_t n = 0;
    char *buf = plat_read_file(path, MAX_INPUT_FILE, &n);
    if (!buf) {
        fprintf(stderr, "error: --score-ids: cannot read %s\n", path);
        return -1;
    }
    jv *v = json_parse(buf, n);
    free(buf);
    int count = -1;
    if (!v || v->type != J_ARR) {
        fprintf(stderr, "error: --score-ids: %s is not a JSON array of token ids\n", path);
    } else if ((size_t)(head > 0 && head < v->n ? head : v->n) > cap) {
        fprintf(stderr, "error: --score-ids: %s holds %d ids, more than this context can "
                "take (--score-tokens scores the first N)\n", path, v->n);
    } else {
        count = head > 0 && head < v->n ? head : v->n;
        for (int i = 0; i < count; i++) {
            jv *e = v->items[i];
            if (e->type != J_NUM || !e->num_int || e->num < 0 || e->num >= n_vocab) {
                fprintf(stderr, "error: --score-ids: entry %d of %s is not a token id of this "
                        "vocabulary (0 to %d)\n", i, path, n_vocab - 1);
                count = -1;
                break;
            }
            toks[i] = (int32_t)e->num;
        }
    }
    jv_free(v);
    return count;
}

static int run_score(cli_opts *o, cli_run *rt, const char *load_path) {
    int n_prompt;
    // Teacher-forced scoring: log P(token | prefix) over the RAW prompt bytes,
    // solo by default (one forward per position, the sampler's numerics), since
    // the batched CPU forward is not bit-identical (max |dlp| ~1e-6).
    // RUNNER_SCORE_CHUNKED=1 takes the ~10x faster batched path (tests/test_score.py).
    if (!o->score_ids && (!o->prompt || !*o->prompt)) {
        fprintf(stderr, "error: --score needs a prompt (-p or -f) or --score-ids\n");
        return 1;
    }
    // --score-out: the document goes to a file (runner derive's sub-runs);
    // diagnostics stay on stderr
    if (o->score_out && !plat_freopen(o->score_out, "w", stdout)) {
        fprintf(stderr, "error: cannot write --score-out %s\n", o->score_out);
        return 1;
    }
    if (o->score_ids) {
        // the reference's own ids: no tokenizer in the arithmetic being scored
        n_prompt = score_ids_read(o->score_ids, rt->toks, rt->tok_cap, rt->m.n_vocab,
                                  o->score_tokens);
        if (n_prompt < 0) return 1;
    } else {
        char *p = prompt_copy(o->prompt);
        n_prompt = tok_encode(&rt->tok, p, rt->toks, (int)rt->tok_cap, !o->no_bos,
                              !rt->tok.literal_controls);
        free(p);
        if (n_prompt < 0) {
            fprintf(stderr, "error: out of memory tokenizing prompt\n");
            return 1;
        }
    }
    // --score-tokens: the head of the text only, so a window over a long
    // corpus (runner derive's measurement) fits a short context
    if (o->score_tokens > 0 && n_prompt > o->score_tokens) n_prompt = o->score_tokens;
    if (n_prompt < 2) {
        fprintf(stderr, "error: --score needs at least 2 tokens to score "
                "a transition (got %d)\n", n_prompt);
        return 1;
    }
    if (n_prompt > rt->m.n_ctx) {
        fprintf(stderr, "error: --score prompt is %d tokens, context is "
                "%d\n", n_prompt, rt->m.n_ctx);
        return 1;
    }
    const char *ch_env = getenv("RUNNER_SCORE_CHUNKED");
    bool solo = !(ch_env && *ch_env && strcmp(ch_env, "0") != 0);
    // RUNNER_SCORE_MICRO=N (2 to MODEL_BATCH_MAX): every position is one
    // column of an N-wide decode microbatch, the text in column 0 and N-1 more
    // instances of the same file decoding the same text beside it, so a
    // microbatch route (Metal's RUNNER_METAL_BATCH_TILES) gets its D1 row
    // against the solo score. A column's logits depend only on its own
    // inputs on every route, so the companions' text does not matter. Refused
    // when the backend declines the microbatch: the score would be solo.
    int micro = (int)env_i64("RUNNER_SCORE_MICRO", 0, MODEL_BATCH_MAX, 0);
    if (micro == 1) micro = 0;
    if (micro && !solo) {
        fprintf(stderr, "error: RUNNER_SCORE_MICRO and RUNNER_SCORE_CHUNKED "
                "name different routes; set one\n");
        return 1;
    }
    // RUNNER_SCORE_ROWS=N (R22.11), with RUNNER_SCORE_CHUNKED=1: the wide
    // route, N rows a forward (at most -b), each row's head after a plain
    // batch forward (model_score_row_logits). The keep route's rows are capped
    // at 64 because it also files every row's recurrent state for a verify
    // rollback, which scoring never takes; a file larger than memory reads
    // its experts once a forward, so the forward's width sets the run's time.
    // Host route only.
    int wide = (int)env_i64("RUNNER_SCORE_ROWS", 0, INT_MAX, 0);
    if (wide && (solo || micro || rt->m.gpu)) {
        fprintf(stderr, "error: RUNNER_SCORE_ROWS is chunked --score's wide route: it needs "
                "RUNNER_SCORE_CHUNKED=1 on the host route (--gpu off), without "
                "RUNNER_SCORE_MICRO\n");
        return 1;
    }
    // Test-only (RUNNER_TEST_SCORE_EXACT_PREFILL): drives chunked --score
    // (--gpu off) through model_forward_verify (prefill_pass = false,
    // t_mv_exact = true) to gate CPU reference-route prefill-then-decode byte
    // identity (tests/test_qwen4_qsa.py, R22 G4 Gate 2); remove if
    // tests/test_qwen4_qsa.py's score-level check is retired or folded into a
    // C-only verify gate after R22 admission.
    const char *ep_env = getenv("RUNNER_TEST_SCORE_EXACT_PREFILL");
    const bool exact_prefill = ep_env && ep_env[0] && strcmp(ep_env, "0") != 0;
    if (exact_prefill && (solo || micro || wide || rt->m.gpu)) {
        fprintf(stderr, "error: RUNNER_TEST_SCORE_EXACT_PREFILL needs "
                "RUNNER_SCORE_CHUNKED=1 on the host route (--gpu off), without "
                "RUNNER_SCORE_ROWS or RUNNER_SCORE_MICRO\n");
        return 1;
    }
    model_t *mx = NULL;
    model_batch *mb = NULL;
    if (micro) {
        mx = calloc((size_t)micro - 1, sizeof(model_t));
        model_t *seqs[MODEL_BATCH_MAX] = { &rt->m };
        int loaded = 0;
        bool ok = mx != NULL;
        model_params sib_mp = o->mp;
        sib_mp.vram_sibling_slot = true;
        for (int i = 0; ok && i < micro - 1; i++) {
            ok = model_load(&mx[i], load_path, &sib_mp);
            if (ok) seqs[1 + loaded++] = &mx[i];
        }
        if (ok) mb = model_batch_create(seqs, micro);
        if (!ok || !model_batch_engaged(mb)) {
            fprintf(stderr, "error: RUNNER_SCORE_MICRO=%d: %s\n", micro,
                    ok ? "the backend declined the microbatch for this model, "
                         "so the score would be solo"
                       : "cannot load the companion instances");
            model_batch_free(mb);
            for (int i = 0; i < loaded; i++) model_free(&mx[i]);
            free(mx);
            return 1;
        }
    }
    // n_special (additive): 1 when the tokenizer prepended BOS, so a reader
    // can line positions of the text up across files (runner derive,
    // --score-ref, and gold-logits.py's own special-prefix rule)
    // --score-ids adds nothing: every id is the file's
    int n_special = !o->score_ids && !o->no_bos && rt->tok.add_bos && rt->tok.bos_id >= 0 &&
                    n_prompt > 0 && rt->toks[0] == rt->tok.bos_id;
    ref_logits_reader ref_r;
    memset(&ref_r, 0, sizeof ref_r);
    bool ref_on = false;
    ref_logits_row_result *ref_rows = NULL;
    int n_ref_rows = 0;
    char ref_why[512] = "";
    if (o->score_ref) {
        if (!ref_logits_open(o->score_ref, rt->m.n_vocab, n_special,
                             rt->toks, n_prompt, &ref_r, ref_why, sizeof ref_why)) {
            if (micro) {
                model_batch_free(mb);
                for (int i = 0; i < micro - 1; i++) model_free(&mx[i]);
                free(mx);
            }
            fprintf(stderr, "error: --score-ref: %s\n", ref_why);
            return 1;
        }
        ref_rows = malloc(sizeof *ref_rows * (size_t)(n_prompt - 1));
        if (!ref_rows) {
            ref_logits_close(&ref_r);
            if (micro) {
                model_batch_free(mb);
                for (int i = 0; i < micro - 1; i++) model_free(&mx[i]);
                free(mx);
            }
            fprintf(stderr, "error: out of memory for --score-ref\n");
            return 1;
        }
        ref_on = true;
    }
    printf("{\"schema_version\":\"xyntetik.runner.score.v1\","
           "\"n_tokens\":%d,\"n_scored\":%d,\"tokens\":[", n_prompt,
           n_prompt - 1);
    for (int i = 0; i < n_prompt; i++)
        printf("%s%d", i ? "," : "", rt->toks[i]);
    printf("],\"logprobs\":[");
    double total = 0;
    int pos = 0, emitted = 0, fail = 0, top1 = 0;
    // the first scored transition whose log-probability is not finite, or -1:
    // a suppressed token sits at -1e30, finite, so only a non-finite forward
    // gets here, and the document then reads null where the number was
    int nonfinite = -1;
    char nb[32];
    int32_t *argmaxes = malloc(sizeof(int32_t) * (size_t)n_prompt);
    if (!argmaxes) {
        if (ref_on) { ref_logits_close(&ref_r); free(ref_rows); }
        if (micro) {
            model_batch_free(mb);
            for (int i = 0; i < micro - 1; i++) model_free(&mx[i]);
            free(mx);
        }
        return 1;
    }
    // --score-top: each position's distribution head, for a comparison at the
    // distribution level (KL against a reference) in one pass of the text
    int ntop = o->score_top < rt->m.n_vocab ? o->score_top : rt->m.n_vocab;
    int *top_id = NULL;
    float *top_lp = NULL;
    if (ntop > 0) {
        top_id = malloc(sizeof(int) * (size_t)ntop * (size_t)n_prompt);
        top_lp = malloc(sizeof(float) * (size_t)ntop * (size_t)n_prompt);
        if (!top_id || !top_lp) {
            free(top_id); free(top_lp); free(argmaxes);
            if (ref_on) { ref_logits_close(&ref_r); free(ref_rows); }
            if (micro) {
                model_batch_free(mb);
                for (int i = 0; i < micro - 1; i++) model_free(&mx[i]);
                free(mx);
            }
            fprintf(stderr, "error: out of memory for --score-top\n");
            return 1;
        }
    }
    // R4.40: the text is one sequence of n_prompt tokens, scored on the
    // LongRoPE set that length takes from its first position
    model_rope_for_len(&rt->m, n_prompt);
    // RUNNER_SCORE_SOLO_FROM=N (R22.11): with RUNNER_SCORE_CHUNKED=1, the
    // positions from N on are scored one token a forward, the decode step's
    // own route, after a chunked prefill of the first N (a long context, then
    // generation-shaped steps with everything the prefill left in place)
    int solo_from = (int)env_i64("RUNNER_SCORE_SOLO_FROM", 0, INT_MAX, 0);
    while (pos < n_prompt - 1 && !fail) {
        int k = n_prompt - 1 - pos;
        int cap = wide ? wide
                : rt->m.spec_batch < rt->m.n_batch ? rt->m.spec_batch : rt->m.n_batch;
        if (cap > rt->m.n_batch) cap = rt->m.n_batch;
        if (solo_from > 0 && pos < solo_from && cap > solo_from - pos) cap = solo_from - pos;
        if (solo_from > 0 && pos >= solo_from) cap = 1;
        if (k > cap) k = cap;
        // R4.51: a chunk is a prefill pass on a CPU-only run, as a prompt's
        // feed is (R3.60): every product takes the batch route at every width,
        // so a short last chunk, one row included, is computed as a full one
        // and -b does not move a row. Off the CPU the device's kernels make no
        // width claim, and a one-row chunk there stays the solo step. The
        // positions RUNNER_SCORE_SOLO_FROM hands to the decode step stay its
        // own route (one row, not a prefill pass).
        const bool solo_here = solo_from > 0 && pos >= solo_from;
        const bool prefill = !solo_here && !exact_prefill && model_batch_is_prefill(&rt->m);
        rt->m.prefill_pass = prefill;
        bool ran = !solo &&
            (exact_prefill
                ? (!solo_here && model_forward_verify(&rt->m, rt->toks + pos, k, pos))
                : ((k > 1 || prefill) &&
                   (wide ? (model_forward_batch(&rt->m, rt->toks + pos, k, pos, false),
                            !rt->m.kv_sync_failed)
                         : model_forward_batch_keep(&rt->m, rt->toks + pos, k, pos))));
        rt->m.prefill_pass = false;
        if (ran) {
            for (int b = 0; b < k; b++) {
                float *lg = wide ? model_score_row_logits(&rt->m, b)
                                 : model_spec_row_logits(&rt->m, b);
                // raw-logit log-softmax through the one normalizer every
                // reported logprob uses (engine_logsumexp, engine.h)
                int arg = 0;
                for (int i = 1; i < rt->m.n_vocab; i++)
                    if (lg[i] > lg[arg]) arg = i;
                float lse = engine_logsumexp(lg, rt->m.n_vocab);
                float lp = lg[rt->toks[pos + b + 1]] - lse;
                if (ntop > 0)
                    score_top_fill(lg, rt->m.n_vocab, lse, ntop,
                                   top_id + (size_t)emitted * ntop,
                                   top_lp + (size_t)emitted * ntop);
                if (ref_on) {
                    int64_t frow = 0;
                    if (ref_logits_want_pos(&ref_r, emitted, &frow)) {
                        if (!ref_logits_score_row(&ref_r, emitted, frow, lg,
                                                  &ref_rows[n_ref_rows],
                                                  ref_why, sizeof ref_why)) {
                            fail = 2;
                            break;
                        }
                        n_ref_rows++;
                    }
                }
                argmaxes[emitted] = arg;
                if (nonfinite < 0 && !fp_finite_f64(lp)) nonfinite = pos + b + 1;
                printf("%s%s", emitted++ ? "," : "", json_numg(nb, 9, lp));
                total += lp;
                if (arg == rt->toks[pos + b + 1]) top1++;
            }
            pos += k;
        } else {
            float *lg = NULL;
            if (micro) {
                int idx[MODEL_BATCH_MAX], mpos[MODEL_BATCH_MAX];
                int32_t mtok[MODEL_BATCH_MAX];
                float *mout[MODEL_BATCH_MAX];
                for (int i = 0; i < micro; i++) {
                    idx[i] = i; mtok[i] = rt->toks[pos]; mpos[i] = pos;
                }
                if (model_batch_decode(mb, idx, mtok, mpos, micro, mout))
                    lg = mout[0];
            } else {
                lg = model_forward(&rt->m, rt->toks[pos], pos);
            }
            if (!lg) { fail = 1; break; }
            int arg = 0;
            for (int i = 1; i < rt->m.n_vocab; i++)
                if (lg[i] > lg[arg]) arg = i;
            float lse = engine_logsumexp(lg, rt->m.n_vocab);
            float lp = lg[rt->toks[pos + 1]] - lse;
            if (ntop > 0)
                score_top_fill(lg, rt->m.n_vocab, lse, ntop,
                               top_id + (size_t)emitted * ntop,
                               top_lp + (size_t)emitted * ntop);
            if (ref_on) {
                int64_t frow = 0;
                if (ref_logits_want_pos(&ref_r, emitted, &frow)) {
                    if (!ref_logits_score_row(&ref_r, emitted, frow, lg,
                                              &ref_rows[n_ref_rows],
                                              ref_why, sizeof ref_why)) {
                        fail = 2;
                        break;
                    }
                    n_ref_rows++;
                }
            }
            argmaxes[emitted] = arg;
            if (nonfinite < 0 && !fp_finite_f64(lp)) nonfinite = pos + 1;
            printf("%s%s", emitted++ ? "," : "", json_numg(nb, 9, lp));
            total += lp;
            if (arg == rt->toks[pos + 1]) top1++;
            pos += 1;
        }
    }
    if (micro) {
        model_batch_free(mb);
        for (int i = 0; i < micro - 1; i++) model_free(&mx[i]);
        free(mx);
    }
    if (fail) {
        free(argmaxes); free(top_id); free(top_lp);
        if (ref_on) { ref_logits_close(&ref_r); free(ref_rows); }
        printf("]}\n");
        if (fail == 2)
            fprintf(stderr, "error: --score-ref: %s\n", ref_why);
        else
            fprintf(stderr, "error: forward pass failed at position %d\n", pos);
        return 1;
    }
    // top1 is the self-check anchor: NLL alone cannot tell a working
    // scorer from a broken one, because a wrong number is still a number.
    // The absolute next-token argmax rate is bounded by facts outside this
    // implementation - a token with p > 0.5 IS the argmax, and an argmax
    // token has p >= 1/n_vocab - so a harness can bracket top1 from the
    // logprobs alone and refuse a run that disagrees with itself.
    double nll = -total, mean = nll / (n_prompt - 1);
    // per-position argmax ids (additive field): a second engine's
    // top-1 at the same prefix compares against these
    printf("],\"argmax\":[");
    for (int i = 0; i < emitted; i++)
        printf("%s%d", i ? "," : "", argmaxes[i]);
    free(argmaxes);
    if (ntop > 0) {
        // [[id, logprob], ...] per position, best first (additive field)
        printf("],\"top\":[");
        for (int i = 0; i < emitted; i++) {
            printf("%s[", i ? "," : "");
            for (int j = 0; j < ntop; j++)
                printf("%s[%d,%s]", j ? "," : "", top_id[(size_t)i * ntop + j],
                       json_numg(nb, 9, top_lp[(size_t)i * ntop + j]));
            printf("]");
        }
        free(top_id); free(top_lp);
    }
    // score_route (additive, last): the model file (name and bytes), the path
    // the forwards took (solo or keep, with the widest rows) and the backend's
    // detail line. A comparison of two routes of one file reads it, because two
    // solo scores never reach a prefill GEMM and say nothing about one; a byte
    // comparison of two scores leaves it out (scripts/score_record.py)
    // (R19.17.1: a split set is named as the set, whichever part opened it: the first part's name and every part's
    // bytes, gguf_set_name; a single file is itself)
    char mset[4096];
    uint32_t mparts = 1;
    long long msetbytes = -1;
    const bool mis_set = o->model_path && gguf_set_name(o->model_path, mset, sizeof mset, &mparts, &msetbytes) &&
                         mparts > 1;
    const char *mbase = plat_path_base(mis_set ? mset : o->model_path ? o->model_path : "");
    char mesc[600], mjson[700];
    json_escape(mbase, strlen(mbase), mesc, sizeof mesc);
    plat_stat_t mst;
    long long mbytes = mis_set ? msetbytes
                     : o->model_path && plat_stat(o->model_path, &mst) == 0 ? (long long)mst.st_size : -1;
    snprintf(mjson, sizeof mjson, "{\"file\":\"%s\",\"bytes\":%lld}", mesc, mbytes);
    char sroute[1800];
    model_score_route_json(&rt->m, mjson, sroute, sizeof sroute);
    // nll and its mean are null after a non-finite log-probability, and the
    // perplexity also when it overflows alone (a mean past 709 nats)
    char nt[32], nm[32], np[32];
    printf("],\"n_vocab\":%d,\"top1\":%d,\"top1_rate\":%.9g,"
           "\"nll_total\":%s,\"nll_mean\":%s,\"ppl\":%s,\"n_special\":%d,\"score_route\":%s",
           rt->m.n_vocab, top1, (double)top1 / (n_prompt - 1),
           json_numg(nt, 9, nll), json_numg(nm, 9, mean), json_numg(np, 9, exp(mean)),
           n_special, sroute);
    if (ref_on) {
        // full rows: the exact full-vocabulary KL; a topk reference: the
        // pooled top-K KL, a lower bound on it (ref_logits.h)
        char kl_method[40];
        ref_logits_method(&ref_r.m, kl_method);
        printf(",\"ref_manifest_sha256\":\"%s\",\"ref_logits_sha256\":\"%s\","
               "\"ref_kl_method\":\"%s\",\"ref_kl_version\":1,\"ref_kl_direction\":\"" REF_KL_DIRECTION "\",\"ref_rows\":[",
               ref_r.m.manifest_sha256, ref_r.m.logits_sha256, kl_method);
        for (int i = 0; i < n_ref_rows; i++) {
            const ref_logits_row_result *rr = &ref_rows[i];
            printf("%s{\"pos\":%d,\"kld\":%.17g,\"gold_margin\":%.17g,"
                   "\"gold_top1\":%d,\"cand_top1\":%d,\"agree\":%s,\"max_abs\":%.17g}",
                   i ? "," : "", (int)rr->pos, rr->kld, rr->gold_margin,
                   (int)rr->gold_top1, (int)rr->cand_top1,
                   rr->agree ? "true" : "false", rr->max_abs);
        }
        printf("]");
        ref_logits_close(&ref_r);
        free(ref_rows);
    }
    printf("}\n");
    // the paths and kernels the forwards took, on stderr: the kernel counters
    // show a route's kernels ran
    char route[6144];
    model_route_json(&rt->m, route, sizeof route);
    fprintf(stderr, "score: route %s\n", route);
    if (nonfinite >= 0) {
        fprintf(stderr, "error: --score: the log-probability of token %d is not "
                "finite, so the forward is not; the document reads null there\n",
                nonfinite);
        return 1;
    }
    return 0;
}

// The findings array of a doctor report: one JSON object per finding, and the
// worst severity seen (0 ok, 1 degraded, 2 broken; an info finding moves
// nothing).
typedef struct { sbuf *out; int n, worst; } doctor_findings;

static void doctor_finding(doctor_findings *f, int sev, const char *code,
                           const char *detail, const char *next) {
    sb_fmt(f->out, "%s{\"severity\":\"%s\",\"code\":\"%s\",\"detail\":\"%s\","
                   "\"next_step\":\"%s\"}", f->n++ ? "," : "",
           sev == 2 ? "broken" : sev == 1 ? "degraded" : "info", code, detail, next);
    if (sev > f->worst) f->worst = sev;
}

static int run_doctor(cli_opts *o, cli_run *rt, int tmpl_override) {
    double t0;
    int n_prompt;
    // One explicitly invoked report a user can attach to a slowness, nonsense or
    // tool-call question: what this process did (backend layers, template,
    // sampler) and one short chat probe through the chat path, as findings with a
    // next step. No content leaves the machine, and none is recorded in the
    // report unless --doctor-include-text asks for it.
    int dt = tmpl_override >= 0 ? tmpl_override
           : template_detect(gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL), &rt->tok);
    bool have_tmpl_text = gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL) != NULL;
    bool native = false;
    const char *fam = tool_family_for(dt, &native);
    template_bind_think_tags(dt, &rt->m.think_open, &rt->m.think_close);
    template_bind_tokenizer(dt, &rt->tok);
    template_bind_split_tags(dt, &rt->tok, rt->m.think_open, &rt->m.split_open,
                             &rt->m.split_close);
    engine_bind_think_tokens(&rt->e);
    static const char question[] = "What is 2+2? Answer with just the number.";
    chat_msg dmsg[1] = { { .role = "user", .content = question } };
    char *rendered = render_prompt_alloc(dt, dmsg, 1, true, THINK_OFF, NULL,
                                         sizeof question + 1024);
    if (!rendered) {
        fprintf(stderr, "error: out of memory rendering the probe\n");
        return 1;
    }
    n_prompt = tok_encode_prompt(&rt->tok, rendered, rt->toks, (int)rt->tok_cap, !o->no_bos);
    free(rendered);
    bool probe_ran = false, probe_stop = false, probe_has4 = false;
    bool probe_leak = false, probe_empty = true;
    double d_ptime = 0, d_gtime = 0;
    int d_gen = 0;
    outcap_t dout = {0};
    enum { DOCTOR_TOKENS = 48 };
    if (n_prompt > 0 && n_prompt + DOCTOR_TOKENS < rt->m.n_ctx) {
        t0 = now_s();
        float *logits = engine_feed(&rt->e, rt->toks, n_prompt);
        d_ptime = now_s() - t0;
        if (logits) {
            d_gen = engine_generate(&rt->e, logits, DOCTOR_TOKENS, outcap_cb,
                                    &dout, &d_gtime);
            probe_ran = !dout.failed && !cli_fwd_fault(&rt->e);   // a cut-short probe is no probe
            probe_stop = rt->e.hit_stop;
        }
    }
    if (probe_ran && dout.buf) {
        dout.buf[dout.n] = 0;
        for (size_t i = 0; i < dout.n; i++)
            if (!strchr(" \t\r\n", dout.buf[i])) probe_empty = false;
        probe_has4 = strchr(dout.buf, '4') != NULL;
        static const char *const marks[] = {
            "<|im_start|>", "<|im_end|>", "[INST]", "<<SYS>>", "<|eot_id|>",
            "<start_of_turn>", "<|start_header_id|>", "<|end|>", "<|user|>",
            "<SPECIAL_", "<|start_of_role|>" };
        for (size_t i = 0; i < sizeof marks / sizeof *marks; i++)
            if (strstr(dout.buf, marks[i])) probe_leak = true;
    }
    char gname[128] = "";
    bool gpu_there = gpu_available(gname, (int)sizeof gname);
    size_t vfree = 0, vtotal = 0;
    bool vram_ok = gpu_there && gpu_mem_info(&vfree, &vtotal);
    bool asked_gpu = o->mp.gpu_mode != GPU_OFF;
    const bool on_gpu = model_uses_gpu(&rt->m);
    const int n_layers = model_layer_count(&rt->m);
    const int n_gpu_layers = model_gpu_layer_count(&rt->m);
    const char *backend = model_backend_name(&rt->m);
    sbuf r = {0};
    sb_lit(&r, "{\"schema\":\"xyntetik.runner.doctor.v1\",\"runner\":{\"version\":\"" RUNNER_VERSION "\"},");
    // identity: what the file says it is, never where it lives (R19.17.1: a split set by the set's name, beside the
    // whole set's bytes, which file_size holds for a set)
    const char *bn = plat_path_base(cli_model_name(rt, o->model_path));
    sb_lit(&r, "\"model\":{\"file\":\"");
    sb_esc(&r, bn, strlen(bn));
    sb_fmt(&r, "\",\"bytes\":%llu,\"architecture\":\"", (unsigned long long)rt->m.file_size);
    sb_esc(&r, rt->m.arch, strlen(rt->m.arch));
    const char *gn = gguf_get_str(&rt->m.gf, "general.name", "");
    sb_lit(&r, "\",\"name\":\"");
    sb_esc(&r, gn, strlen(gn));
    sb_fmt(&r, "\",\"layers\":%d,\"trained_context\":%d,\"adapter\":%s},",
           n_layers, rt->m.n_ctx_train, o->lora_path ? "true" : "false");
    sb_fmt(&r, "\"placement\":{\"requested\":\"%s\",\"backend\":\"%s\","
               "\"gpu_layers\":%d,\"layers\":%d,\"device\":\"",
           asked_gpu ? "auto" : "off", backend, n_gpu_layers, n_layers);
    sb_esc(&r, gname, strlen(gname));
    sb_lit(&r, "\"");
    if (vram_ok)
        sb_fmt(&r, ",\"vram_total_bytes\":%llu,\"vram_free_bytes\":%llu",
               (unsigned long long)vtotal, (unsigned long long)vfree);
    sb_fmt(&r, "},\"context\":{\"tokens\":%d,\"kv\":\"%s\"},", rt->m.n_ctx,
           model_kv_name(&rt->m));
    sb_fmt(&r, "\"template\":{\"name\":\"%s\",\"recognised\":%s,"
               "\"from_file\":%s,\"tool_family\":\"%s\",\"native_tool_protocol\":%s},",
           template_name(dt), dt == TMPL_LLAMA2_FALLBACK ? "false" : "true",
           have_tmpl_text ? "true" : "false", fam, native ? "true" : "false");
    sb_lit(&r, "\"sampling\":\"");
    sb_esc(&r, rt->sampling, strlen(rt->sampling));
    // what this process may use: inside a container, the host narrowed by
    // its cgroup limits (the finding below names both when they differ)
    plat_capacity cap;
    plat_capacity_get(&cap);
    sb_fmt(&r, "\",\"memory\":{\"ram_total_bytes\":%llu,\"ram_available_bytes\":%llu},",
           (unsigned long long)cap.ram_bytes,
           (unsigned long long)cap.ram_available_bytes);
    sb_fmt(&r, "\"timings\":{\"load_s\":%.3f,\"threads\":%d", rt->load_s,
           tpool_size(rt->m.tp));
    if (probe_ran)
        sb_fmt(&r, ",\"prompt_tokens\":%d,\"prompt_s\":%.3f,\"prompt_tok_s\":%.2f,"
                   "\"generated_tokens\":%d,\"gen_s\":%.3f,\"gen_tok_s\":%.2f",
               n_prompt, d_ptime, n_prompt / (d_ptime > 0 ? d_ptime : 1e-9),
               d_gen, d_gtime, d_gen / (d_gtime > 0 ? d_gtime : 1e-9));
    sb_fmt(&r, "},\"probe\":{\"ran\":%s,\"thinking\":\"off\",\"stopped_by_itself\":%s,"
               "\"answer_found\":%s,\"empty\":%s,\"template_markup_in_reply\":%s",
           probe_ran ? "true" : "false", probe_stop ? "true" : "false",
           probe_has4 ? "true" : "false", probe_empty ? "true" : "false",
           probe_leak ? "true" : "false");
    if (o->doctor_text && probe_ran && dout.buf) {
        sb_lit(&r, ",\"question\":\"");
        sb_esc(&r, question, sizeof question - 1);
        sb_lit(&r, "\",\"reply\":\"");
        sb_esc(&r, dout.buf, dout.n);
        sb_lit(&r, "\"");
    }
    sb_lit(&r, "},\"findings\":[");
    doctor_findings fd = { &r, 0, 0 };
    if (dt == TMPL_LLAMA2_FALLBACK)
        doctor_finding(&fd, 2, "template_not_recognised",
                "the model's chat template is not one this build renders; llama-2 markup is used, which the model was not trained on",
                "pass --chat-template NAME for a supported family, or report the model so its template can be added");
    if (rt->tok.pre_unknown[0]) {
        // the name is stored with every byte outside [A-Za-z0-9._-] replaced,
        // so it goes into the JSON as it is
        char det[192];
        snprintf(det, sizeof det, "tokenizer pre '%s' unknown, GPT-2 split assumed: "
                 "text may tokenize differently from the publisher's tokenizer",
                 rt->tok.pre_unknown);
        doctor_finding(&fd, 1, "tokenizer_pre_unknown", det,
                "compare a few strings against the model's own tokenizer, and report the model so its split rule can be added");
    }
    if (asked_gpu && gpu_there && !on_gpu)
        doctor_finding(&fd, 1, "gpu_not_used",
                "a GPU is present and was not used for this model; the load output above the report names the reason",
                "read the load lines for the refusal; a quantization or architecture without a device kernel runs on the CPU");
    else if (on_gpu && n_gpu_layers < n_layers)
        doctor_finding(&fd, 1, "partial_offload",
                "only some layers are on the GPU, so every token crosses between device and host",
                "use a smaller quantization or a shorter -c so the whole model fits, or accept the split");
    if (!asked_gpu && gpu_there)
        doctor_finding(&fd, 1, "gpu_disabled_by_flag",
                "the run asked for --gpu off although a GPU is present",
                "drop --gpu off to let the model use the device");
    if (!probe_ran)
        doctor_finding(&fd, 2, "probe_did_not_run",
                "the probe prompt could not be rendered, tokenized or fed in this context",
                "raise -c, and if it still fails report the model with this file");
    else {
        if (probe_leak)
            doctor_finding(&fd, 2, "template_markup_in_reply",
                    "the reply contains chat-template markers, so turn framing or stop tokens do not match the model",
                    "check the template name above against the model card; try --chat-template");
        if (!probe_stop)
            doctor_finding(&fd, 1, "did_not_stop",
                    "the model did not end its turn within the probe's 48 tokens",
                    "if replies run on in real use, the stop token or the template is wrong for this model");
        if (probe_empty)
            doctor_finding(&fd, 2, "empty_reply",
                    "the model produced no visible text",
                    "check the template and that the file is an instruct or chat model");
        else if (!probe_has4)
            doctor_finding(&fd, 1, "wrong_answer",
                    "the reply to a one-step arithmetic question does not contain the answer",
                    "a very small or heavily quantized model can miss it; otherwise suspect the template or the file");
        if (d_gen > 4 && d_gen / (d_gtime > 0 ? d_gtime : 1e-9) < 1.0)
            doctor_finding(&fd, 1, "very_slow_decode",
                    "generation is under one token per second",
                    "check available RAM against the model size with --fit; a model larger than RAM pages from disk");
    }
    if (cap.ram_available_bytes && rt->m.file_size > cap.ram_available_bytes && !on_gpu)
        doctor_finding(&fd, 1, "file_larger_than_available_ram",
                "the model file is larger than the RAM available right now",
                "close other programs, pick a smaller quantization, or run --fit for the exact numbers");
    if (cap.cpu_cores != cap.host_cpu_cores || cap.ram_bytes != cap.host_ram_bytes) {
        // not a fault: the run is sized to what the container allows, and a
        // reader comparing this report with the machine needs both numbers
        char lim[192], part[96];
        snprintf(lim, sizeof lim, "container limits apply:");
        if (cap.cpu_cores != cap.host_cpu_cores) {
            snprintf(part, sizeof part, " %d of %d CPUs", cap.cpu_cores, cap.host_cpu_cores);
            strncat(lim, part, sizeof lim - strlen(lim) - 1);
        }
        if (cap.ram_bytes != cap.host_ram_bytes) {
            snprintf(part, sizeof part, "%s %.1f GiB of %.1f GiB RAM",
                     cap.cpu_cores != cap.host_cpu_cores ? "," : "",
                     (double)cap.ram_bytes / (double)(1ull << 30),
                     (double)cap.host_ram_bytes / (double)(1ull << 30));
            strncat(lim, part, sizeof lim - strlen(lim) - 1);
        }
        doctor_finding(&fd, 0, "container_limits", lim,
                "threads, the batch and the RAM checks are sized from these limits; raise the container's CPU or memory limit to give Runner more, or set -t");
    }
    sb_fmt(&r, "],\"verdict\":\"%s\",\"shareable\":\"%s\"}\n",
           fd.worst == 2 ? "broken" : fd.worst == 1 ? "degraded" : "ok",
           o->doctor_text ? "contains the probe question and the model's reply; read before sharing"
                       : "no prompt or reply text; file name and machine sizes only");
    if (r.failed) {
        free(r.s); free(dout.buf);
        fprintf(stderr, "error: out of memory building the report\n");
        return 1;
    }
    fwrite(r.s, 1, r.n, stdout);
    free(r.s);
    free(dout.buf);
    return fd.worst == 2 ? 2 : 0;
}

static int run_bench(cli_opts *o, cli_run *rt) {
    double ptime, gtime, t0;
    int n_prompt, n_gen;
    // A bench that stops at EOS measures the model's chattiness, not the
    // engine: instruct models that answer a bare prompt with instant EOS
    // reported "0.0 tok/s". Decode every requested token.
    rt->e.ignore_eos = true;
    // A ten-token default measured nothing that matters: on the first
    // outside install this bench looked healthy while a real 2,100-token
    // prompt took 89 s to reach its first word, because prefill — not
    // decode — was the wall. Absent an explicit -p/-f, benchmark a
    // realistic prefill instead, clamped to whatever context exists.
    enum { BENCH_PROMPT_TOKENS = 512 };
    char *p = NULL;
    if (o->prompt) {
        p = prompt_copy(o->prompt);
    } else {
        static const char para[] =
            "The lighthouse keeper recorded the weather every morning: "
            "wind direction, cloud cover, the height of the swell against "
            "the north rocks, and the hour the fog lifted. ";
        size_t one = sizeof(para) - 1;
        size_t reps = (size_t)BENCH_PROMPT_TOKENS / 8 + 2;  // >= target tok
        p = malloc(one * reps + 1);
        if (p) {
            p[0] = 0;
            for (size_t r = 0; r < reps; r++) memcpy(p + r * one, para, one);
            p[one * reps] = 0;
        }
    }
    if (!p) {
        fprintf(stderr, "error: out of memory building benchmark prompt\n");
        return 1;
    }
    n_prompt = tok_encode(&rt->tok, p, rt->toks, (int)rt->tok_cap, !o->no_bos,
                              !rt->tok.literal_controls);
    if (n_prompt < 0) {
        fprintf(stderr, "error: out of memory tokenizing benchmark prompt\n");
        free(p);
        return 1;
    }
    if (!o->prompt) {
        // Truncating the synthesized prompt is safe (it is filler) and is
        // what keeps the default runnable on a small context.
        int want = BENCH_PROMPT_TOKENS;
        // leave the decode phase its tokens, or the rate it reports is
        // measured over a couple of steps on a small-context model
        int room = rt->m.n_ctx - (o->n_predict > 0 ? o->n_predict : 0) - 1;
        if (room < 1) room = rt->m.n_ctx - 1;
        if (want > room) want = room;
        if (n_prompt > want) n_prompt = want;
    }
    if (n_prompt == 0 || n_prompt >= rt->m.n_ctx) {
        fprintf(stderr, "error: benchmark prompt does not fit context\n");
        free(p);
        return 1;
    }
    t0 = now_s();
    float *logits = engine_feed(&rt->e, rt->toks, n_prompt);
    ptime = now_s() - t0;
    if (!logits) {
        if (cli_fwd_fault(&rt->e)) fprintf(stderr, "error: the benchmark prompt's forward %s\n", cli_fwd_fault(&rt->e));
        else fprintf(stderr, "error: benchmark prompt exceeds context\n");
        free(p);
        return 1;
    }
    n_gen = engine_generate(&rt->e, logits, o->n_predict, discard_cb, NULL, &gtime);
    if (cli_fwd_fault(&rt->e)) {
        // a rate over a cut-short run measures the failure, not the route
        fprintf(stderr, "error: the benchmark's generation stopped after %d token%s: %s\n",
                n_gen, n_gen == 1 ? "" : "s", cli_gen_fault(&rt->e));
        free(p);
        return 1;
    }
    char esc_model[1024];
    const char *bench_model = cli_model_name(rt, o->model_path);   // R19.17.1: a split set by the set's name
    json_escape(bench_model, strlen(bench_model), esc_model, sizeof(esc_model));
    // prompt_s is time-to-first-token for this prompt length: the number
    // an editor-assistant user actually waits on, and the one a rate alone
    // hides. Both phases report seconds beside their rates.
    // the route the decode ran (plan P1): a rate means nothing without it
    char route[6144];
    model_route_json(&rt->m, route, sizeof route);
    printf("{\"model\":\"%s\",\"arch\":\"%s\",\"context\":%d,"
           "\"gpu_layers\":%d,\"layers\":%d,\"prompt_tokens\":%d,"
           "\"generated_tokens\":%d,\"prompt_tok_s\":%.3f,"
           "\"gen_tok_s\":%.3f,\"prompt_s\":%.3f,\"gen_s\":%.3f,\"route\":%s}\n",
           esc_model, rt->m.arch, rt->m.n_ctx, model_gpu_layer_count(&rt->m), model_layer_count(&rt->m),
           n_prompt, n_gen,
           n_prompt / (ptime > 0 ? ptime : 1e-9),
           n_gen / (gtime > 0 ? gtime : 1e-9), ptime, gtime, route);
    free(p);
    return 0;
}

// After the closing speeds: a device that failed mid-run left the rest to the
// CPU, and the speeds are then the CPU's. The one line gpu_runtime_failure
// prints comes before the first tile, and a harness that keeps only the end
// of stderr never sees it (R3.31: a forced 32K split finished on the CPU in
// 84 minutes with nothing at the end to say so).
static void gpu_lost_note(const model_t *m) {
    if (m->gpu_lost)
        fprintf(stderr, "gpu: this run finished on the CPU (%s); the speeds "
                "above are the CPU's\n", m->route_fallback);
}

static int run_resume(cli_opts *o, cli_run *rt, session_image *simg, const char *load_path) {
    // R1.3: continue a suspended generation from its image, exactly
    const session_meta *sm = &simg->meta;
    char have[65];
    const char *why = NULL;
    char keywhy[320];
    if (!envelope_file_sha256(load_path, have) || strcmp(have, sm->model_sha256))
        why = "-m is not the model the image was made with (model sha256)";
    if (!why) why = session_key_mismatch(sm, &rt->e, keywhy, sizeof keywhy);
    if (!why && (simg->n_vocab != rt->m.n_vocab ||
                 simg->state_n != engine_state_bytes_at(&rt->m, sm->n_tokens)))
        why = "the image's state does not fit this model";
    if (!why && !engine_state_load(&rt->e, simg->tokens, sm->n_tokens, simg->state))
        why = ENGINE_STATE_UNRESUMABLE;
    if (!why) session_restore_mark(&rt->e, sm);   // R3.60
    if (why) {
        fprintf(stderr, "error: --resume %s: %s\n", o->resume_path, why);
        session_image_free(simg);
        return 1;
    }
    char bsha[65] = "";
    char *exe = plat_executable_path();
    if (exe) envelope_file_sha256(exe, bsha);
    free(exe);
    if (strcmp(bsha, sm->binary_sha256) != 0)
        fprintf(stderr, "session: resumed by another binary than the one that "
                "suspended it; the continuation is exact only on that one\n");
    engine_gen_resume(&rt->e, sm->max_new, sm->n_prompt, sm->generated);
    float *lg = malloc(sizeof(float) * (size_t)rt->m.n_vocab);
    if (!lg) { session_image_free(simg); return 1; }
    memcpy(lg, simg->logits, sizeof(float) * (size_t)rt->m.n_vocab);
    fprintf(stderr, "resumed %s: %d tokens, %d of %d generated%s\n",
            o->resume_path, sm->n_tokens, sm->generated, sm->max_new,
            o->fork_seed_given ? " (forked: new rng seed)" : "");
    double st0 = now_s();
    const float *last = NULL;
    bool live = session_steps(&rt->e, lg, o->suspend_after, stdout_cb, NULL, &last);
    bool suspended = live && rt->e.gen_count < rt->e.gen_max;
    int rc = 0;
    if (o->session_out) {
        if (live) {
            if (!session_image_out(o->session_out, &rt->e, load_path, last,
                                   sm->n_prompt, sm->max_new, o->json_mode,
                                   o->ignore_eos, o->schema_file))
                rc = 1;
        } else {
            fprintf(stderr, "error: session: the generation ended before the "
                    "image point; no image written\n");
            rc = 1;
        }
    }
    if (!suspended) engine_gen_end(&rt->e, stdout_cb, NULL, NULL);
    printf("\n");
    double gt = now_s() - st0;
    int n_new = rt->e.gen_count - sm->generated;
    if (rt->e.hit_stop && !o->json_mode) fprintf(stderr, "[end of text]\n");
    fprintf(stderr, "\nresumed gen: %d tok, %.2f tok/s\n", n_new,
            n_new / (gt > 0 ? gt : 1e-9));
    gpu_lost_note(&rt->m);
    free(lg);
    session_image_free(simg);
    return rc;
}

static bool cli_decode_and_encode_images(const cli_opts *o, runner_vision_model *vm,
                                         runner_vision_embed embs[16]) {
    if (!vm) {
        fprintf(stderr, "error: --image requires --mmproj FILE\n");
        return false;
    }
    char verr[256] = "";
    for (int k = 0; k < o->n_images; k++) {
        runner_vision_image img = {0};
        if (!runner_vision_decode_image_file(o->image_paths[k], &img, verr, sizeof verr) ||
            !runner_vision_encode_image(vm, &img, &embs[k], verr, sizeof verr)) {
            runner_vision_image_free(&img);
            for (int j = 0; j <= k; j++) runner_vision_embed_free(&embs[j]);
            fprintf(stderr, "error: --image %s: %s\n", o->image_paths[k], verr);
            return false;
        }
        runner_vision_image_free(&img);
    }
    return true;
}

static bool cli_expand_mm_turn(const cli_opts *o, cli_run *rt, const char *user_text,
                               bool raw_first, int tmpl, bool add_bos,
                               const runner_vision_embed *embs, int n_images,
                               bool *out_chat_mode, render_state *out_rs, int *out_n_prompt) {
    if (out_chat_mode) *out_chat_mode = false;
    if (out_rs) memset(out_rs, 0, sizeof *out_rs);
    char verr[256] = "";
    int32_t *exp_toks = NULL;
    int exp_n = 0;
    runner_mm_turn *mm_t = NULL;
    bool expanded = false;

    if (raw_first) {
        int32_t *base_toks = NULL;
        int base_n = tok_encode_fit(&rt->tok, user_text ? user_text : "", add_bos, TOK_RAW, 0, &base_toks);
        expanded = (base_n > 0) &&
                   runner_vision_expand_tokens(rt->m.vision, &rt->tok, base_toks, base_n,
                                               embs, n_images, &exp_toks, &exp_n, &mm_t,
                                               verr, sizeof verr);
        free(base_toks);
    }

    int32_t *chat_base_toks = NULL;
    int chat_base_n = -1;
    if (!expanded) {
        template_bind_think_tags(tmpl, &rt->m.think_open, &rt->m.think_close);
        template_bind_tokenizer(tmpl, &rt->tok);
        template_bind_split_tags(tmpl, &rt->tok, rt->m.think_open, &rt->m.split_open,
                                 &rt->m.split_close);
        engine_bind_think_tokens(&rt->e);

        sbuf jb = {0};
        sb_lit(&jb, "{\"role\":\"user\",\"content\":[");
        for (int k = 0; k < n_images; k++) {
            if (k > 0) sb_lit(&jb, ",");
            sb_lit(&jb, "{\"type\":\"image_url\",\"image_url\":{\"url\":\"img\"}}");
        }
        if (user_text && user_text[0]) {
            sb_lit(&jb, ",{\"type\":\"text\",\"text\":\"");
            sb_esc(&jb, user_text, strlen(user_text));
            sb_lit(&jb, "\"}");
        }
        sb_lit(&jb, "]}");
        jv *umsg = !jb.failed ? json_parse(jb.s, jb.n) : NULL;
        free(jb.s);
        if (!umsg) {
            fprintf(stderr, "error: out of memory building multimodal message\n");
            return false;
        }
        const char *sys_p = o->system_prompt
                          ? o->system_prompt
                          : template_default_system(tmpl, gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL), false);
        chat_msg msgs[2];
        int n_msgs = 0;
        if (sys_p && sys_p[0])
            msgs[n_msgs++] = (chat_msg){ .role = "system", .content = sys_p };
        msgs[n_msgs++] = (chat_msg){ .role = "user", .content = "", .source = umsg };
        if (tmpl == TMPL_INKLING2 && o->thinking == THINK_OFF)
            msgs[0].effort = template_inkling_effort_none();
        render_state local_rs = {0};
        char *rendered = render_prompt_state_alloc(tmpl, msgs, n_msgs, true,
                                                   o->thinking | THINK_VISION_OK, NULL,
                                                   (user_text ? strlen(user_text) : 0) + 1024, &local_rs);
        jv_free(umsg);
        if (!rendered) {
            fprintf(stderr, "error: failed to render multimodal chat template (%s)\n", template_name(tmpl));
            return false;
        }
        if (out_rs) *out_rs = local_rs;
        chat_base_n = tok_encode_fit(&rt->tok, rendered, add_bos, TOK_PROMPT, 0, &chat_base_toks);
        free(rendered);
        verr[0] = 0;
        expanded = (chat_base_n > 0) &&
                   runner_vision_expand_tokens(rt->m.vision, &rt->tok, chat_base_toks, chat_base_n,
                                               embs, n_images, &exp_toks, &exp_n, &mm_t,
                                               verr, sizeof verr);
        if (expanded && out_chat_mode) *out_chat_mode = true;
    }

    if (!expanded) {
        // Raw/base or fallback-template GGUF without vision placeholder tokens: insert markers right after BOS.
        int32_t mid = runner_vision_marker_id(rt->m.vision, &rt->tok);
        int32_t *raw_t = NULL;
        int raw_n = -1;
        if (!raw_first && chat_base_n > 0) {
            raw_t = chat_base_toks;
            raw_n = chat_base_n;
            chat_base_toks = NULL;
        } else if (mid >= 0 && mid < rt->m.n_vocab) {
            raw_n = tok_encode_fit(&rt->tok, user_text ? user_text : "", add_bos, TOK_RAW, 0, &raw_t);
        }
        if (raw_n >= 0 && mid >= 0 && mid < rt->m.n_vocab) {
            int ins = (add_bos && rt->tok.add_bos && raw_n >= 1 && raw_t[0] == rt->tok.bos_id) ? 1 : 0;
            int32_t *mbuf = malloc(sizeof(*mbuf) * ((size_t)raw_n + (size_t)n_images));
            if (mbuf) {
                int w = 0;
                for (int i = 0; i < ins; i++) mbuf[w++] = raw_t[i];
                for (int k = 0; k < n_images; k++) mbuf[w++] = mid;
                for (int i = ins; i < raw_n; i++) mbuf[w++] = raw_t[i];
                verr[0] = 0;
                expanded = runner_vision_expand_tokens(rt->m.vision, &rt->tok, mbuf, w,
                                                       embs, n_images, &exp_toks, &exp_n, &mm_t,
                                                       verr, sizeof verr);
                if (expanded && !raw_first && out_chat_mode) *out_chat_mode = true;
                free(mbuf);
            }
        }
        free(raw_t);
    }
    free(chat_base_toks);

    if (!expanded) {
        fprintf(stderr, "error: multimodal token expansion failed: %s\n", verr);
        return false;
    }
    if ((size_t)exp_n > rt->tok_cap) {
        int32_t *nt = realloc(rt->toks, (size_t)exp_n * sizeof(int32_t));
        if (!nt) {
            free(exp_toks);
            runner_mm_turn_free(mm_t);
            fprintf(stderr, "error: out of memory growing prompt token buffer\n");
            return false;
        }
        rt->toks = nt;
        rt->tok_cap = (size_t)exp_n;
    }
    memcpy(rt->toks, exp_toks, (size_t)exp_n * sizeof(int32_t));
    free(exp_toks);
    *out_n_prompt = exp_n;
    model_mm_set_turn(&rt->m, mm_t);
    return true;
}

static int run_oneshot(cli_opts *o, cli_run *rt, const char *load_path, bool wm_on,
                       const wm_key *wmk, const wm_state *cli_wm, int tmpl_override) {
    double ptime, gtime, t0;
    int n_prompt, n_gen;
    bool mm_chat_mode = false;
    int mm_tmpl = -1;
    render_state mm_rs = {0};
    // one-shot completion (or multimodal vision turn when --image is given)
    char *p = prompt_copy(o->prompt);
    if (o->n_images > 0) {
        runner_vision_embed embs[16];
        memset(embs, 0, sizeof embs);
        if (!cli_decode_and_encode_images(o, rt->m.vision, embs)) {
            free(p);
            return 1;
        }
        mm_tmpl = tmpl_override >= 0 ? tmpl_override
                : template_detect(gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL), &rt->tok);
        bool mm_ok = cli_expand_mm_turn(o, rt, p, true, mm_tmpl, !o->no_bos,
                                        embs, o->n_images, &mm_chat_mode, &mm_rs, &n_prompt);
        for (int j = 0; j < o->n_images; j++) runner_vision_embed_free(&embs[j]);
        if (!mm_ok) {
            free(p);
            return 1;
        }
    } else {
        n_prompt = tok_encode(&rt->tok, p, rt->toks, (int)rt->tok_cap, !o->no_bos,
                                  !rt->tok.literal_controls);
    }
    if (n_prompt < 0) { fprintf(stderr, "error: out of memory tokenizing prompt\n"); free(p); return 1; }
    if (n_prompt == 0) { fprintf(stderr, "error: empty prompt\n"); free(p); return 1; }
    if (n_prompt >= rt->m.n_ctx) {
        fprintf(stderr, "error: prompt is %d tokens but context is %d — "
                "rerun with -c %d or larger\n", n_prompt, rt->m.n_ctx,
                (n_prompt + o->n_predict + 1023) / 1024 * 1024);
        free(p);
        return 1;
    }
    if (o->verbose) {
        fprintf(stderr, "prompt tokens (%d):", n_prompt);
        for (int i = 0; i < n_prompt && i < 64; i++) fprintf(stderr, " %d", rt->toks[i]);
        fprintf(stderr, "\n");
    }
    t0 = now_s();
    float *logits = engine_feed(&rt->e, rt->toks, n_prompt);
    ptime = now_s() - t0;
    if (!logits) {
        // the prompt fits (checked above): an empty row is a failed forward
        if (cli_fwd_fault(&rt->e)) fprintf(stderr, "error: the prompt's forward %s\n", cli_fwd_fault(&rt->e));
        else fprintf(stderr, "error: prompt exceeds context\n");
        free(p);
        return 1;
    }

    if (!mm_chat_mode && !o->prompt_file && !o->json_mode && !o->schema_file)
        printf("%s", p); // don't echo file/json/schema/multimodal-chat prompts
    fflush(stdout);
    // --transcript: the seed recorded is the value the sampler STARTS
    // from (it mutates as it draws), and the output bytes are captured
    // verbatim as they stream
    uint64_t t_seed = o->smp.rng;
    outcap_t ocap = { .echo = true };
    int s_rc = 0;
    if (o->session_out) {
        // R1.3: the step loop, stopped at --suspend-after or the budget,
        // and imaged there while the generation is live
        double st0 = now_s();
        engine_gen_begin(&rt->e, o->n_predict);
        const float *last = NULL;
        bool live = session_steps(&rt->e, logits, o->suspend_after, stdout_cb, NULL, &last);
        bool suspended = live && rt->e.gen_count < rt->e.gen_max;
        if (live) {
            if (!session_image_out(o->session_out, &rt->e, load_path, last, n_prompt,
                                   o->n_predict, o->json_mode, o->ignore_eos, o->schema_file))
                s_rc = 1;
        } else {
            // an ended generation has nothing left to resume; asked for an
            // image and given none is a failure, not a quiet success
            fprintf(stderr, "error: session: the generation ended before the "
                    "image point; no image written\n");
            s_rc = 1;
        }
        // a suspended document stays open: closing it is the resumed
        // run's business, at its own end
        n_gen = suspended ? rt->e.gen_count : engine_gen_end(&rt->e, stdout_cb, NULL, NULL);
        gtime = now_s() - st0;
    } else if (mm_chat_mode && !o->transcript_path) {
        chat_out co = { .in_think = false };
        if (mm_rs.reasoning_open)
            think_init_reasoning(&co.ts, rt->m.think_open, rt->m.think_close);
        else if (think_split_is_control(rt->m.think_open, rt->m.split_open, true,
                                        rt->e.schema || rt->e.json_mode))
            think_init(&co.ts, rt->m.split_open, rt->m.split_close);
        else
            think_init(&co.ts, rt->m.think_open, rt->m.think_close);
        rt->e.spell_think = think_split_is_control(rt->m.think_open, rt->m.split_open, true,
                                                   rt->e.schema || rt->e.json_mode);
        rt->e.n_spell = 0;
        if (!rt->e.schema && !rt->e.json_mode) {
            engine_spell_control(&rt->e, rt->m.think_open);
            engine_spell_control(&rt->e, rt->m.think_close);
        }
        if (mm_tmpl == TMPL_INKLING2 && !rt->e.schema && !rt->e.json_mode) {
            int hdr_stops[4];
            int nh = template_inkling_turn_header_stops(&rt->tok, hdr_stops, 4);
            engine_set_request_stops(&rt->e, hdr_stops, nh);
        }
        think_trim_newlines(&co.ts, rt->m.think_trim_nl);
        rt->e.spec_governor_off = (o->transcript_path != NULL);
        n_gen = engine_generate(&rt->e, logits, o->n_predict, chat_cb, &co, &gtime);
        think_finish(&co.ts, chat_emit, &co);
        if (co.in_think) fputs("\n[/thinking]", stdout);
        think_free(&co.ts);
    } else {
        rt->e.spec_governor_off = (o->transcript_path != NULL);
        n_gen = engine_generate(&rt->e, logits, o->n_predict,
                                o->transcript_path ? outcap_cb : stdout_cb,
                                o->transcript_path ? &ocap : NULL, &gtime);
    }
    printf("\n");
    if (rt->e.hit_stop && !o->json_mode) fprintf(stderr, "[end of text]\n");
    else if ((o->n_predict < 0 || n_gen < o->n_predict) && rt->e.pos >= rt->m.n_ctx - 1) {
        // the context filled before -n did: say so, or the reply just stops
        if (o->n_predict < 0)
            fprintf(stderr, "[context full: -c %d holds the prompt and %d generated "
                    "tokens; rerun with a larger -c]\n", rt->m.n_ctx, n_gen);
        else
            fprintf(stderr, "[context full: -c %d holds the prompt and %d of the %d "
                    "tokens -n asked for; rerun with -c %d or larger]\n", rt->m.n_ctx,
                    n_gen, o->n_predict, (n_prompt + o->n_predict + 1023) / 1024 * 1024);
    }
    fprintf(stderr, "\nprompt: %d tok, %.2f tok/s | gen: %d tok, %.2f tok/s\n",
            n_prompt, n_prompt / (ptime > 0 ? ptime : 1e-9),
            n_gen, n_gen / (gtime > 0 ? gtime : 1e-9));
    gpu_lost_note(&rt->m);
    model_debug_time_report();
    if (cli_fwd_fault(&rt->e)) {
        // no receipt for a run a failed forward cut short: its output is not the model's answer
        fprintf(stderr, "error: generation stopped: %s after %d token%s\n",
                cli_gen_fault(&rt->e), n_gen, n_gen == 1 ? "" : "s");
        free(ocap.buf);
        free(p);
        return 1;
    }
    int t_rc = 0;
    if (o->transcript_path) {
        const char *prev_hash = rt->prev_hash;   // read before the load (cli_main)
        char gname[128] = "";
        const bool on_gpu = model_uses_gpu(&rt->m);
        if (on_gpu && !gpu_available(gname, sizeof gname))
            snprintf(gname, sizeof gname, "gpu");
        // R1.1.2: what shaped the output beyond the sampler, so --verify
        // replays it under the same constraints or refuses it
        char cons[256] = "", schema_sha[65] = "";
        size_t cn = 0;
        if (o->schema_file && !schema_file_digest(o->schema_file, schema_sha))
            snprintf(schema_sha, sizeof schema_sha, "unknown");
        if (o->schema_file)
            cn += (size_t)snprintf(cons + cn, sizeof cons - cn,
                                   "{\"kind\":\"json_schema\",\"sha256\":\"%s\"}",
                                   schema_sha);
        if (o->json_mode)
            cn += (size_t)snprintf(cons + cn, sizeof cons - cn,
                                   "%s{\"kind\":\"json_mode\"}", cn ? "," : "");
        if (o->ignore_eos)
            cn += (size_t)snprintf(cons + cn, sizeof cons - cn,
                                   "%s{\"kind\":\"ignore_eos\"}", cn ? "," : "");
        char cons_json[260] = "";
        if (cn) snprintf(cons_json, sizeof cons_json, "[%s]", cons);
        char wm_json[192] = "";
        if (wm_on)
            snprintf(wm_json, sizeof wm_json,
                     "{\"scheme\":\"%s\",\"key_id\":\"%s\",\"layers\":%d,"
                     "\"context\":%d,\"marked_tokens\":%d}", WM_SCHEME,
                     wmk->id, WM_LAYERS, WM_CONTEXT, cli_wm->marked);
        char *transcript_exe = plat_executable_path();
        char route_json[MODEL_ROUTE_RECEIPT_CAP];
        model_route_receipt_json(&rt->m, route_json, sizeof route_json);
        tok_route_append(route_json, sizeof route_json, &rt->tok);
        transcript_info ti = {
            .out_path = o->transcript_path,
            .runner_version = RUNNER_VERSION,
            .executable_path = transcript_exe,
            .compiler = __VERSION__,
            .build_flavor = RUNNER_BUILD_FLAVOR,
#ifdef _WIN32
            .os = "windows",
#elif defined(__APPLE__)
            .os = "macos",
#else
            .os = "linux",
#endif
            .arch = RUNNER_BUILD_ARCH,
            .device = on_gpu ? gname : "cpu",
            .gpu = on_gpu,
            .gpu_layers = model_gpu_layer_count(&rt->m),
            .gpu_window = gpu_prompt_window(&rt->m),
            .gpu_route = gpu_route_record(&rt->m),
            .threads = tpool_size(rt->m.tp), .n_ctx = rt->m.n_ctx,
            .n_batch = rt->m.n_batch, .kv_q8 = rt->m.kv_q8, .kv_fp4 = rt->m.kv_fp4,
            .kv_split = rt->m.kv_split, .kv_f32 = rt->m.kv_f32,
            .model_path = load_path,
            .route_json = route_json,
            .adapter_path = o->lora_path, .adapter_scale = o->lora_scale,
            .seed = t_seed,
            .temp = rt->e.smp->temp, .top_p = rt->e.smp->top_p,
            .min_p = rt->e.smp->min_p,
            .repeat_penalty = rt->e.smp->repeat_penalty,
            .top_k = rt->e.smp->top_k, .n_predict = o->n_predict,
            .bos = !o->no_bos,
            .prompt_text = p,
            .prompt_tokens = rt->toks, .n_prompt = n_prompt,
            .output_text = ocap.buf, .output_text_len = ocap.n,
            .output_tokens = rt->e.hist + n_prompt, .n_output = n_gen,
            .hit_stop = rt->e.hit_stop,
            .prev_hash = prev_hash[0] ? prev_hash : NULL,
            .sign_key_path = o->sign_key,
            .spec_source = rt->e.dm ? "model" : rt->e.mtp_on ? "mtp"
                         : rt->e.lookup_on ? "lookup" : NULL,
            .spec_default = rt->e.draft_default,
            .spec_rounds = rt->e.spec_st.rounds,
            .spec_drafted = rt->e.spec_st.drafted,
            .spec_accepted = rt->e.spec_st.accepted,
            .spec_lk_drafted = rt->e.spec_st.lk_drafted,
            .spec_lk_accepted = rt->e.spec_st.lk_accepted,
            .model_sig_json = rt->model_sig_json[0] ? rt->model_sig_json : NULL,
            .adapter_sig_json = rt->adapter_sig_json[0] ? rt->adapter_sig_json : NULL,
            .constraints_json = cons_json[0] ? cons_json : NULL,
            .watermark_json = wm_json[0] ? wm_json : NULL,
            .envelope_known = rt->env_known,
            .envelope_state = rt->env_state,
        };
        if (ocap.failed) {
            fprintf(stderr, "error: transcript: out of memory capturing "
                    "output\n");
            t_rc = 1;
        } else if (transcript_write(&ti))
            fprintf(stderr, "transcript -> %s\n", o->transcript_path);
        else
            t_rc = 1;
        free(transcript_exe);
        free(ocap.buf);
    }
    free(p);
    return t_rc | s_rc;
}

// interactive chat
// resolved and validated up with the serve checks, so it is a TMPL_* here
static int run_chat(cli_opts *o, cli_run *rt, int tmpl_override) {
    double gtime;
    int n_prompt, n_gen;
    int tmpl = -1;
    if (tmpl_override >= 0) tmpl = tmpl_override;
    if (tmpl < 0)
        tmpl = template_detect(gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL), &rt->tok);
    template_bind_think_tags(tmpl, &rt->m.think_open, &rt->m.think_close);
    template_bind_tokenizer(tmpl, &rt->tok);
    template_bind_split_tags(tmpl, &rt->tok, rt->m.think_open, &rt->m.split_open,
                             &rt->m.split_close);
    engine_bind_think_tokens(&rt->e);
    if (!o->system_prompt)
        o->system_prompt = template_default_system(
            tmpl, gguf_get_str(&rt->m.gf, "tokenizer.chat_template", NULL),
            false);
    if (!o->system_prompt) o->system_prompt = "You are a helpful assistant.";

    runner_vision_embed chat_embs[16];
    memset(chat_embs, 0, sizeof chat_embs);
    bool pending_images = (o->n_images > 0);
    if (pending_images && !cli_decode_and_encode_images(o, rt->m.vision, chat_embs))
        return 1;

    fprintf(stderr, "chat mode (template: %s) — Ctrl-D or /exit to quit\n\n",
            template_name(tmpl));

    bool first_turn = true;
    int fatal_rc = 0;
    for (;;) {
        fprintf(stderr, "> ");
        bool line_oom = false;
        char *line = read_line(stdin, &line_oom);
        if (!line) {
            if (line_oom) fprintf(stderr, "[out of memory reading input]\n");
            break;
        }
        if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) { free(line); break; }
        if (!line[0]) { free(line); continue; }

        render_state rs;
        memset(&rs, 0, sizeof rs);
        if (pending_images) {
            bool mm_ok = cli_expand_mm_turn(o, rt, line, false, tmpl,
                                            first_turn && !o->no_bos,
                                            chat_embs, o->n_images, NULL, &rs, &n_prompt);
            free(line);
            for (int j = 0; j < o->n_images; j++) runner_vision_embed_free(&chat_embs[j]);
            pending_images = false;
            if (!mm_ok) { fatal_rc = 1; break; }
            first_turn = false;
        } else {
            chat_msg msgs[2];
            int n_msgs = 0;
            if (first_turn && o->system_prompt[0])
                msgs[n_msgs++] = (chat_msg){
                    .role = "system", .content = o->system_prompt,
                };
            msgs[n_msgs++] = (chat_msg){ .role = "user", .content = line };
            if (tmpl == TMPL_INKLING2 && o->thinking == THINK_OFF)
                msgs[0].effort = template_inkling_effort_none();
            // Measured, never estimated — the same rule the server holds itself
            // to. render_messages truncates the TAIL, so a fixed buffer that a
            // long --system overruns does not fail the turn, it deletes the
            // question and the generation header and asks something else.
            char *rendered = render_prompt_state_alloc(tmpl, msgs, n_msgs, true, o->thinking,
                                                       NULL, strlen(line) +
                                                       strlen(o->system_prompt) + 1024, &rs);
            free(line);   // the render is the only reader; every path below is safe
            if (!rendered) {
                fprintf(stderr, "[out of memory rendering the prompt — turn skipped]\n");
                continue;
            }
            n_prompt = tok_encode_prompt(&rt->tok, rendered, rt->toks, (int)rt->tok_cap,
                                         first_turn && !o->no_bos);
            free(rendered);
            first_turn = false;
        }

        if (n_prompt < 0) {
            fprintf(stderr, "[out of memory tokenizing input — turn skipped]\n");
            continue;
        }
        if (rt->e.pos + n_prompt >= rt->m.n_ctx) {
            fprintf(stderr, "[context full — restart to continue]\n");
            break;
        }
        float *logits = engine_feed(&rt->e, rt->toks, n_prompt);
        if (!logits) {
            if (cli_fwd_fault(&rt->e)) fprintf(stderr, "error: the turn's forward %s\n", cli_fwd_fault(&rt->e));
            else fprintf(stderr, "[context full]\n");
            break;
        }

        jsonv_init(&rt->e.jv); // fresh JSON constraint per turn
        chat_out co = { .in_think = false };
        // The turn starts where the rendered prompt left it (render_state),
        // the seam the server reads too: a prompt that opened a reasoning
        // segment (Harmony's primed analysis channel, the `<think>` of Qwen
        // 3.5 and 3.8, Granite 4.2, Nemotron) is reasoning from its first
        // token, and a content-first split would never see the open marker
        // and print the model's reasoning as the answer.
        if (rs.reasoning_open)
            think_init_reasoning(&co.ts, rt->m.think_open, rt->m.think_close);
        else if (think_split_is_control(rt->m.think_open, rt->m.split_open, true,
                                        rt->e.schema || rt->e.json_mode))
            think_init(&co.ts, rt->m.split_open, rt->m.split_close);
        else
            think_init(&co.ts, rt->m.think_open, rt->m.think_close);
        // as the server's chat turn does: control-token think tags are
        // spelled for the split, by the same rule (R2.15)
        rt->e.spell_think = think_split_is_control(rt->m.think_open, rt->m.split_open, true,
                                                   rt->e.schema || rt->e.json_mode);
        rt->e.n_spell = 0;
        if (!rt->e.schema && !rt->e.json_mode) {
            engine_spell_control(&rt->e, rt->m.think_open);
            engine_spell_control(&rt->e, rt->m.think_close);
        }
        if (tmpl == TMPL_INKLING2 && !rt->e.schema && !rt->e.json_mode) {
            int hdr_stops[4];
            int nh = template_inkling_turn_header_stops(&rt->tok, hdr_stops, 4);
            engine_set_request_stops(&rt->e, hdr_stops, nh);
        } else {
            engine_set_request_stops(&rt->e, NULL, 0);
        }
        think_trim_newlines(&co.ts, rt->m.think_trim_nl);
        rt->e.spec_governor_off = (o->transcript_path != NULL);
        n_gen = engine_generate(&rt->e, logits, o->n_predict, chat_cb, &co, &gtime);
        const char *hdr = (tmpl == TMPL_INKLING2 && rt->e.hit_stop && rt->e.stop_id >= 0)
                        ? tok_raw(&rt->tok, rt->e.stop_id) : NULL;
        think_finish(&co.ts, chat_emit, &co);
        if (co.in_think) fputs("\n[/thinking]", stdout);
        think_free(&co.ts);
        printf("\n");
        if (hdr && template_is_inkling_turn_header(hdr))
            fprintf(stderr, "[ended_at=turn_header %s]\n", hdr);
        fprintf(stderr, "[%d tok, %.1f tok/s]\n",
                n_gen, n_gen / (gtime > 0 ? gtime : 1e-9));
        if (cli_fwd_fault(&rt->e)) {
            // no further turn is answered after a failed forward
            fprintf(stderr, "error: generation stopped: %s after %d token%s\n",
                    cli_gen_fault(&rt->e), n_gen, n_gen == 1 ? "" : "s");
            break;
        }
    }
    if (pending_images)
        for (int j = 0; j < o->n_images; j++) runner_vision_embed_free(&chat_embs[j]);
    return (fatal_rc || cli_fwd_fault(&rt->e)) ? 1 : 0;
}

// The prompt buffer cli_resolve_inputs builds (-p unescaped, -f appended)
// is the caller's: main frees it after every exit of the run, the refusals
// between resolving the inputs and loading the model included.
// `simg` is the caller's: a --resume reads the session image into it, and
// the caller frees it after this returns, on every path. About twenty-five
// returns follow the read (a schema that does not match, the model's flags,
// the load), and only the resume itself freed the image (R6.68.41).
// R17.9 step 4b: attest replay RECORD --sample s --seed S [--report FILE].
// The auditor draws s of the record's M segments (the intervals between its
// checkpoints, the first from the run's start) and each drawn segment is
// replayed by --segment in a child process of this binary, so each starts
// from a clean state: the first interval from the seed's adapter init, as a
// full replay starts, the others from their step-A files. The draw ranks
// segment j by sha256("xyntetik.runner.train.sample.v1|SEED|head|j") and
// takes the s lowest; SEED is the auditor's (never the record's), and the
// header line gives everything a third party needs to redo the draw.
#define SAMPLE_ALGO "xyntetik.runner.train.sample.v1"
typedef struct { char h[65]; int j; } sample_rank;
static int sample_rank_cmp(const void *a, const void *b) {
    // a total order: the hash, then the index (two equal hashes would
    // otherwise leave qsort's order to the C library)
    const sample_rank *x = a, *y = b;
    int c = strcmp(x->h, y->h);
    return c ? c : (x->j > y->j) - (x->j < y->j);
}
static int sample_int_cmp(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}

static int g_cli_argc;
static char **g_cli_argv;

static int run_replay_sample(cli_opts *o, const train_record_host *host, const train_record_opts *to) {
    int argc = g_cli_argc;
    char **argv = g_cli_argv;
    if (!o->sample_given) {
        fprintf(stderr, "error: --seed is the auditor's seed of --sample (runner attest replay RECORD --sample s "
                "--seed S), and --report its report; the sampler's seed is -s\n");
        return 1;
    }
    if (!o->replay_train || o->unlearn_audit) {
        fprintf(stderr, "error: --sample is an option of runner attest replay RECORD\n");
        return 1;
    }
    if (o->replay_segment) {
        fprintf(stderr, "error: --sample draws its segments itself: --sample or --segment, not both\n");
        return 1;
    }
    if (!o->audit_seed) {
        fprintf(stderr, "error: --sample needs --seed S: the auditor's own seed (32 or more hex digits, or os), "
                "chosen after the record is fixed and never taken from it\n");
        return 1;
    }
    char seed[129];
    if (!strcmp(o->audit_seed, "os")) {
        uint8_t b[32];
        if (!plat_random(b, sizeof b)) {
            fprintf(stderr, "error: --seed os: the system's random source failed\n");
            return 1;
        }
        for (int i = 0; i < 32; i++) snprintf(seed + 2 * i, 3, "%02x", b[i]);
    } else {
        size_t n = strlen(o->audit_seed);
        for (size_t i = 0; i < n; i++)
            if (!isxdigit((unsigned char)o->audit_seed[i])) {
                fprintf(stderr, "error: --seed wants hex digits (or os)\n");
                return 1;
            }
        if (n < 32 || n > 128) {
            fprintf(stderr, "error: --seed wants at least 128 bits: 32 to 128 hex digits (or os)\n");
            return 1;
        }
        for (size_t i = 0; i <= n; i++) seed[i] = (char)tolower((unsigned char)o->audit_seed[i]);
    }
    int bounds[257], m = 0, rc = 0;
    char head[65] = "";
    if (!train_record_sample_plan(host, to, bounds, 257, &m, head, &rc)) return rc ? rc : 1;
    int s = o->replay_sample;
    if (s < 1 || s > m) {
        fprintf(stderr, "error: --sample %d: s must be between 1 and %d, the record's segments\n", s, m);
        return 1;
    }
    sample_rank rk[256];
    char line[512];
    for (int j = 0; j < m; j++) {
        int n = snprintf(line, sizeof line, "%s|%s|%s|%d", SAMPLE_ALGO, seed, head, j);
        envelope_data_sha256(line, (size_t)n, rk[j].h);
        rk[j].j = j;
    }
    qsort(rk, (size_t)m, sizeof rk[0], sample_rank_cmp);
    int drawn[256];
    for (int i = 0; i < s; i++) drawn[i] = rk[i].j;
    qsort(drawn, (size_t)s, sizeof drawn[0], sample_int_cmp);
    printf("sample: %s, seed %s, record head %s, %d segments, %d drawn\n", SAMPLE_ALGO, seed, head, m, s);
    printf("sample: drawn");
    for (int i = 0; i < s; i++) printf(" %d..%d", bounds[drawn[i]], bounds[drawn[i] + 1]);
    printf("\n");
    fflush(stdout);
    // each drawn segment in a child: this binary, the caller's arguments
    // without the sample's own, and --segment A..B
    char *exe = plat_executable_path();
    const char **cargv = calloc((size_t)argc + 4, sizeof *cargv);
    if (!exe || !cargv) {
        free(exe);
        free(cargv);
        fprintf(stderr, "error: --sample: out of memory\n");
        return 1;
    }
    int cn = 0;
    cargv[cn++] = exe;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        bool own = !strcmp(a, "--sample") || !strcmp(a, "--seed") || !strcmp(a, "--report");
        if (own) { i++; continue; }
        if (!strncmp(a, "--sample=", 9) || !strncmp(a, "--seed=", 7) || !strncmp(a, "--report=", 9)) continue;
        cargv[cn++] = a;
    }
    char segarg[64];
    cargv[cn++] = "--segment";
    cargv[cn++] = segarg;
    cargv[cn] = NULL;
    int verdict[256], bad = 0, errs = 0;
    for (int i = 0; i < s; i++) {
        snprintf(segarg, sizeof segarg, "%d..%d", bounds[drawn[i]], bounds[drawn[i] + 1]);
        verdict[i] = plat_spawn_wait(cargv);
        fflush(stdout);
        if (verdict[i] == 2) bad++;
        else if (verdict[i] != 0) errs++;   // the child could not finish: no verdict on that segment
    }
    free(cargv);
    free(exe);
    double missed = (double)(m - s) / (double)m;
    const char *word = errs ? "ERROR" : bad ? "MISMATCH" : "VERIFIED";
    if (errs) printf("ERROR sample: %d of the %d drawn segments could not be replayed (no verdict on them)%s\n",
                     errs, s, bad ? ", and others did not verify" : "");
    else if (bad) printf("MISMATCH sample: %d of the %d drawn segments did not verify\n", bad, s);
    else printf("VERIFIED sample: %d of %d segments, byte for byte\n", s, m);
    printf("sample: bound: if k of the %d segments are false, %d random segments miss all of them with probability "
           "C(%d-k,%d)/C(%d,%d); one false segment is missed with probability %.4g. It holds for a seed drawn at "
           "random after the record was fixed and kept from its author; it proves nothing about the segments not "
           "drawn, and an auditor who always picks the same segment proves that segment only.\n",
           m, s, m, s, m, s, missed);
    if (o->audit_report) {
        // never over a file that is not a sample report (the record, a
        // checkpoint, anything else): read its head first
        static const char want[] = "{\"schema_version\":\"xyntetik.runner.sample.v1\"";
        FILE *old = plat_fopen(o->audit_report, "rb");
        if (old) {
            char hb[sizeof want] = "";
            size_t got = fread(hb, 1, sizeof want - 1, old);
            fclose(old);
            if (got != sizeof want - 1 || memcmp(hb, want, sizeof want - 1) != 0) {
                fputs("error: --report ", stderr);
                envelope_print_safe(stderr, o->audit_report, 0, "?", false);
                fputs(" exists and is not a sample report: refusing to overwrite it\n", stderr);
                return 1;
            }
        }
        char tmp[4200];
        // RUNNER_TEST_PARTIAL_SUFFIX fixes the temporary name's suffix, so a
        // test can plant a file there (tests/test_train_segments.py)
        bool made = false;
        FILE *f = plat_fopen_partial(o->audit_report, "partial", tmp, sizeof tmp, &made);
        bool wok = made;
        if (f) {
            fprintf(f, "{\"schema_version\":\"xyntetik.runner.sample.v1\",\"algorithm\":\"%s\",\"record\":", SAMPLE_ALGO);
            fput_json_str(f, plat_path_base(o->replay_train));
            fprintf(f, ",\"record_head\":\"%s\",\"seed\":\"%s\",\"segments\":%d,\"sampled\":%d,\"drawn\":[",
                    head, seed, m, s);
            for (int i = 0; i < s; i++)
                fprintf(f, "%s{\"segment\":\"%d..%d\",\"verdict\":\"%s\"}", i ? "," : "", bounds[drawn[i]],
                        bounds[drawn[i] + 1], verdict[i] == 0 ? "VERIFIED" : verdict[i] == 2 ? "MISMATCH" : "ERROR");
            fprintf(f, "],\"verdict\":\"%s\",\"one_false_missed\":%.4g}\n", word, missed);
            wok = !ferror(f);
            wok = fclose(f) == 0 && wok;
        }
        wok = wok && plat_replace_file(tmp, o->audit_report);
        if (!wok) {
            if (made) plat_remove(tmp);   // only a file this run made: never what was planted there
            fputs("error: cannot write --report ", stderr);
            envelope_print_safe(stderr, o->audit_report, 0, "?", false);
            fputc('\n', stderr);
            return 1;
        }
    }
    return errs ? 1 : bad ? 2 : 0;
}

static int cli_main(int argc, char **argv, char **owned_prompt, session_image *simg) {
    g_cli_argc = argc;   // --sample passes them on to each segment's replay
    g_cli_argv = argv;
    // the model, tokenizer and engine the modes run on, and what the load
    // decided about them; cli_cleanup frees them on every exit after the load
    cli_run rt_state;
    memset(&rt_state, 0, sizeof rt_state);
    rt_state.env_state = ENV_UNCLASSIFIED;
    cli_run *rt = &rt_state;
    cli_verify vr = { .rec = NULL, .rsig = RSIG_NONE };
    // static: the options own strings that live for the process (a fetched
    // model path, an --adapter spec), and cli_main runs once. On the stack
    // they were unreachable by the time the process ended, so a leak check
    // reported every one of them (R6.68.23).
    static cli_opts opts;
    cli_opts_init(&opts);
    cli_opts *o = &opts;
    int rc;   // the exit status a step that ends the process hands back

    if (!cli_parse(o, argc, argv, &rc)) return rc;
    o->bare = argc == 1;
    if (o->pull_spec) return run_pull(o);
    if (o->sizes_only && !o->cached) {
        fprintf(stderr, "error: --sizes-only needs runner cached (--info cached)\n");
        return 1;
    }
    if (o->cached) {
        if (o->cached_other || o->schema_file) {
            fprintf(stderr, "error: runner cached accepts only --json and --sizes-only; %s is not allowed\n",
                    o->cached_other ? o->cached_other : "--json FILE");
            return 1;
        }
        return run_cached(o);
    }
    if (!cli_resolve_shape(o)) return 1;
    if (o->n_loras > 1 &&
        (o->train_path || o->dpo_path || o->train_resume || o->unlearn_parent ||
         o->merge_out || o->rewrite_merge || o->transcript_path || o->receipts_dir ||
         o->verify_path || o->replay_train || o->sign_record || o->check_record ||
         o->export_bundle || o->check_bundle || o->export_pack || o->check_pack ||
         o->sessions_path || o->session_out)) {
        fprintf(stderr, "error: multiple --lora adapters are supported for inference and --score only; "
                "merge first with --merge-lora\n");
        return 1;
    }
    if (!cli_resolve_trust_key(o)) return 1;

    if (!cli_chat_flags_ok(o)) return 1;
    if (run_record_utility(o, &rc)) return rc;
    {
        // R3.60: the source this binary was built from is part of every row's
        // route identity (the receipt prints the same)
        bool dirty = false;
        const char *rev = provenance_build_commit(&dirty);
        // R20: a dirty build is identified by its own bytes, hashed once here.
        // Test seams: RUNNER_TEST_BUILD_DIRTY=1 marks the build dirty (it can
        // only add dirt), RUNNER_TEST_IDENTITY_WAIT=F waits, up to a minute,
        // until F exists before the identity is taken.
        const char *td = getenv("RUNNER_TEST_BUILD_DIRTY");
        if (td && !strcmp(td, "1")) dirty = true;
        const char *tw = getenv("RUNNER_TEST_IDENTITY_WAIT");
        for (int i = 0; tw && *tw && i < 600 && !plat_file_readable(tw); i++) plat_sleep_ms(100);
        // The identity of the image running, never of a file a path names now:
        // on Linux the hash of /proc/self/exe (the image itself), on macOS the
        // loaded image's LC_UUID, on Windows the PE build id in the loaded module's
        // headers (plat_running_image_id: memory, no file), elsewhere none: a
        // value of this process, said once on stderr since it ends cross-process reuse.
        char bid[96] = "";
        if (dirty) {
            char sha[65];
#if defined(__linux__)
            const char *kind = "sha256:/proc/self/exe";
            if (envelope_file_sha256("/proc/self/exe", sha)) snprintf(bid, sizeof bid, "sha256:%s", sha);
#else
            (void)sha;
            if (!plat_running_image_id(bid, sizeof bid)) bid[0] = 0;
            char kbuf[32];
            snprintf(kbuf, sizeof kbuf, "%.*s", (int)strcspn(bid, ":"), bid);
            const char *kind = kbuf;
#endif
            // the test seam names the kind of identity taken (tests/test_route_identity_running_image.py)
            if (td && !strcmp(td, "1"))
                fprintf(stderr, "runner: test: image identity: %s\n", bid[0] ? kind : "none");
            if (!bid[0])
                fprintf(stderr, "runner: warning: this dirty build has no identity of its running image here, so "
                        "it reuses nothing another process persisted (prefix stores, automatic snapshots, "
                        "sessions)\n");
        }
        model_route_set_build(rev ? rev : "", dirty, bid[0] ? bid : NULL);
    }
    cli_replay rp;
    memset(&rp, 0, sizeof rp);
    if (cli_prepare_replay_train(o, &rp, &rc)) return rc;
    // R1.8.1: one key for everything this process marks, replays or scores
    wm_key wmk;
    memset(&wmk, 0, sizeof wmk);
    bool wm_on = false;
    char *detect_text = NULL;
    if (cli_watermark_setup(o, &wmk, &wm_on, &detect_text, &rc)) return rc;
    if (o->keygen_path) return run_keygen(o);
    if (!cli_draft_flags_ok(o)) return 1;
    plat_parent_watch(o->parent_pid);
    if (o->n_threads <= 0 && o->reserve_cpu_pct > 0) {
        o->n_threads = plat_cpu_count() * o->reserve_cpu_pct / 100;
        if (o->n_threads < 1) o->n_threads = 1;
    }
    if (o->fit_path || o->fit_no_model) {
        cli_resolve_threads(o);
        o->mp.n_threads = o->n_threads;
        o->mp.lora_path = o->lora_path;
        o->mp.lora_scale = o->lora_scale;
        o->mp.n_lora_extra = o->n_loras > 1 ? (o->n_loras - 1) : 0;
        for (int li = 0; li < o->mp.n_lora_extra; li++) {
            o->mp.lora_extra_paths[li] = o->lora_paths[li + 1];
            o->mp.lora_extra_scales[li] = o->lora_scales[li + 1];
        }
        o->mp.fit_adapter_paths = o->adapter_paths;
        o->mp.fit_adapter_count = o->n_adapters;
        return run_fit_check(o->fit_path, o->mp.n_ctx, &o->mp, o->parallel,
                             o->train_ctx, o->lora_rank, o->fit_json);
    }
    if (o->recommend)
        return run_recommend(o->roster_path, o->memory_gib,
                             o->ram_share > 0 ? o->ram_share : 0.5);

    if (o->caps) return run_caps();
    if (cli_resolve_inputs(o, argv[0], detect_text != NULL, owned_prompt, &rc))
        return rc;
    if (!cli_prompt_fits_verb(o)) return 1;
    if (cli_prepare_session(o, simg, &rc)) return rc;
    if (cli_prepare_verify(o, &wmk, wm_on, &vr, &rc)) return rc;
    // The record a --transcript run links to is read here, before the load
    // and the generation the new record would follow (R6.68.82). It was read
    // after them, and a previous record that could not be read then ended the
    // run in a crash: the writer was still called, with no path to write.
    if (o->transcript_prev && !o->verify_path && !o->transcript_path) {
        fprintf(stderr, "error: --record-prev links the record this run writes, signs or "
                "verifies to the one before it; this run does none of the three\n");
        return 1;
    }
    if (o->transcript_path && o->transcript_prev && !o->verify_path &&
        !receipt_chain_hash(o->transcript_prev, rt->prev_hash)) {
        fprintf(stderr, "error: --transcript-prev: cannot read the chain hash of %s\n",
                o->transcript_prev);
        return 1;
    }
    cli_resolve_threads(o);

    f16_init();

    // `-m name=path` with --parallel > 1 is one named model, not a swap set.
    // Swap mode is genuinely single-slot (ensure_resident loads slots[0]
    // alone), but with one entry there is nothing to swap to, so the caller
    // keeps their slots and gives up /unload and --ttl instead. server_run
    // still receives the name=path form and keeps the name for /v1/models;
    // what has to happen HERE is the preload, which needs the bare path.
    const char *eq_one = strchr(o->model_path, '=');
    bool one_named = o->serve && o->parallel > 1 && eq_one && eq_one != o->model_path &&
                     eq_one[1] && !strchr(o->model_path, ',');
    const char *load_path = one_named ? eq_one + 1 : o->model_path;
    bool registry = o->serve && eq_one != NULL && !one_named;

    int tmpl_override = -1;
    if (!cli_model_flags_ok(o, &tmpl_override)) return 1;

    // a --train run's report: refused anywhere else rather than ignored
    if (o->train_lp_path && !o->train_path) {
        fprintf(stderr, "error: --train-logprobs reports the --train "
                "objective's forward; pass it with --train\n");
        return 1;
    }
    if (o->train_teacher && !o->train_path) {
        fprintf(stderr, "error: --train-teacher gives --train its targets; "
                "pass it with --train\n");
        return 1;
    }
    if (o->train_gpu && !o->train_path && !o->dpo_path) {
        fprintf(stderr, "error: --train-gpu runs a --train or --train-dpo "
                "step on the GPU; pass it with one\n");
        return 1;
    }
    if (o->train_gpu_budget && !o->train_gpu) {
        fprintf(stderr, "error: --train-gpu-budget sets --train-gpu's device "
                "memory; pass it with --train-gpu\n");
        return 1;
    }
    if (o->train_kv_f32 && !o->train_path && !o->dpo_path) {
        fprintf(stderr, "error: --train-kv-f32 requires --train or --train-dpo\n");
        return 1;
    }
    if (o->recipe_flag && !o->train_path) {
        fprintf(stderr, "error: %s shapes a --train run; pass it with --train\n",
                o->recipe_flag);
        return 1;
    }
    if (o->train_resume && o->lora_path) {
        fprintf(stderr, "error: --train-resume continues the checkpoint's own "
                "adapter; --lora names another\n");
        return 1;
    }
    if (o->train_resume) o->lora_path = o->train_resume;
    if ((o->kill_at || o->kill_metric || o->kill_min_rel != 0.0f) &&
        !(o->kill_at && o->kill_metric)) {
        fprintf(stderr, "error: the kill rule needs --kill-at and --kill-metric "
                "together (--kill-min-rel, 0 by default, with them)\n");
        return 1;
    }
    if (o->kill_metric) {
        bool found = false;
        size_t kn = strlen(o->kill_metric);
        for (int i = 0; i < o->n_eval; i++)
            found |= !strncmp(o->eval_spec[i], o->kill_metric, kn) &&
                     o->eval_spec[i][kn] == '=';
        if (!found) {
            fprintf(stderr, "error: --kill-metric %s names no --train-eval set\n",
                    o->kill_metric);
            return 1;
        }
    }
    if (o->eval_every && !o->n_eval) {
        fprintf(stderr, "error: --eval-every needs a --train-eval set\n");
        return 1;
    }

    if (o->context_out) return run_context_surgery(o, load_path);
    if (o->merge_out) return run_merge_lora(o);
    if (o->type_plan_show) return run_type_plan_show(o);
    if (o->quant_out) return run_quantize(o);
    if (o->quant_error_out) return run_quant_error(o);
    if (!cli_configure_serving(o)) return 1;
    if (!cli_rewrite_flags_ok(o)) return 1;

    if (!cli_require_eval_ok(o, load_path)) return 1;


    if (o->mmproj_path && o->no_mmproj) {
        fprintf(stderr, "error: cannot combine --mmproj and --no-mmproj\n");
        return 1;
    }
    if (o->vision_lora_mode) {
        if (!o->train_path) {
            fprintf(stderr, "error: --vision-lora shapes a --train run; pass it with --train\n");
            return 1;
        }
        if (strcmp(o->vision_lora_mode, "all") &&
            strcmp(o->vision_lora_mode, "projector") &&
            strcmp(o->vision_lora_mode, "off")) {
            fprintf(stderr, "error: --vision-lora expects all, projector or off (got %s)\n",
                    o->vision_lora_mode);
            return 1;
        }
    }

    int mm_auto_matches = 0;
    if (!o->mmproj_path && !o->no_mmproj && !registry && (o->n_images > 0 || o->serve)) {
        o->mmproj_auto_owned = discover_sibling_mmproj(o, load_path, &mm_auto_matches);
        if (o->mmproj_auto_owned) {
            o->mmproj_path = o->mmproj_auto_owned;
            o->mp.vision_auto = (o->n_images == 0);
        }
    }
    if (o->n_images > 0 && !o->mmproj_path) {
        if (mm_auto_matches > 1)
            fprintf(stderr, "error: --image found %d *mmproj*.gguf files beside %s; choose one with --mmproj FILE\n",
                    mm_auto_matches, plat_path_base(load_path));
        else
            fprintf(stderr, "error: --image requires --mmproj FILE\n");
        return 1;
    }
    if (o->vision_lora_mode && strcmp(o->vision_lora_mode, "off") != 0 && !o->mmproj_path) {
        fprintf(stderr, "error: --vision-lora %s requires --mmproj FILE\n", o->vision_lora_mode);
        return 1;
    }

    runner_vision_model *vis_loaded = NULL;
    if (o->mmproj_path) {
        if (registry) {
            fprintf(stderr, "error: --mmproj requires a single model (-m FILE), not a swap registry\n");
            free(o->mmproj_auto_owned);
            return 1;
        }
        char verr[256] = "";
        // Phase 1: open & validate GGUF headers (use_gpu=false) BEFORE cli_load_model so the
        // text LLM gets full VRAM priority and joint text+vision --lora adapters bind cleanly.
        vis_loaded = runner_vision_load(o->mmproj_path, o->n_threads, false, verr, sizeof verr);
        if (!vis_loaded) {
            if (o->mp.vision_auto) {
                fprintf(stderr, "note: ignoring auto-discovered %s: %s\n",
                        plat_path_base(o->mmproj_path), verr);
                o->mmproj_path = NULL;
            } else {
                fprintf(stderr, "error: --mmproj %s: %s\n", o->mmproj_path, verr);
                free(o->mmproj_auto_owned);
                return 1;
            }
        } else {
            o->mp.vision = vis_loaded;
        }
    }

    oms_policy signing = { o->model_sig, o->model_pubkey, o->require_signed_model };
    if (cli_load_model(o, rt, load_path, registry, tmpl_override, &signing, &rc)) {
        runner_vision_free(vis_loaded);
        free(o->mmproj_auto_owned);
        return rc;
    }
    if (vis_loaded && rt->m.vision != vis_loaded) {
        // Auto-discovered sibling had mismatched proj_dim and was declined in model_load.
        // Clear o->mp.vision so --parallel > 1 slots and /unload reloads never touch it.
        runner_vision_free(vis_loaded);
        vis_loaded = NULL;
        o->mmproj_path = NULL;
        free(o->mmproj_auto_owned);
        o->mmproj_auto_owned = NULL;
        o->mp.vision = NULL;
        o->mp.vision_auto = false;
    }
    if (vis_loaded) {
        // Phase 2: bind GPU vision context AFTER the LLM has claimed its VRAM budget,
        // so 16 GB cards automatically take the <40 MiB layer-streamed vision workspace!
        bool want_vis_gpu = (o->mp.gpu_mode != GPU_OFF && !o->train_path && !o->dpo_path) || o->train_gpu;
        if (want_vis_gpu) (void)runner_vision_bind_gpu(vis_loaded);
        fprintf(stderr, "vision: %s%s (%s, %d layers, dim %d -> %d, %s)\n",
                o->mmproj_auto_owned ? "auto-discovered " : "",
                plat_path_base(o->mmproj_path), vis_loaded->proj_type,
                vis_loaded->n_layers, vis_loaded->n_embd, vis_loaded->proj_dim,
                vis_loaded->gpu ? "gpu" : "cpu");
    }
    // R4.48.57: an image this model's --resume would refuse is never written: --session-out (and --suspend-after,
    // which needs it) refuse at the start, with the sentence --resume prints (model_state_resumable)
    // TEST-ONLY RUNNER_TEST_SESSION_WRITE_UNRESUMABLE=1 writes it anyway, as 1.22.0 and 1.22.1 did, so the tests hold
    // --resume's refusal of the images those releases wrote
    const char *wu_ = getenv("RUNNER_TEST_SESSION_WRITE_UNRESUMABLE");
    if (o->session_out && !model_state_resumable(&rt->m) && !(wu_ && !strcmp(wu_, "1"))) {
        fprintf(stderr, "error: %s %s: %s\n", o->suspend_after ? "--suspend-after with --session-out" : "--session-out",
                o->session_out, ENGINE_STATE_UNRESUMABLE);
        cli_cleanup(NULL, NULL, &rt->tok, &rt->m);
        runner_vision_free(vis_loaded);
        free(o->mmproj_auto_owned);
        return 1;
    }

    if (o->serve) {
        if (!registry && rt->m.kimi && model_kimi_async_unverifiable(&rt->m) &&
            (o->receipts_dir || o->record_path)) {
            fprintf(stderr, "error: --record is refused under --serve when RUNNER_KIMI_ASYNC_IO=1 "
                            "makes Kimi cold-expert timing non-deterministic (UNVERIFIABLE)\n");
            cli_cleanup(NULL, NULL, &rt->tok, &rt->m);
            runner_vision_free(vis_loaded);
            free(o->mmproj_auto_owned);
            return 1;
        }
        int src = run_serve(o, rt, &wmk, wm_on, registry, tmpl_override, &signing);
        server_set_vision(NULL);
        runner_vision_free(vis_loaded);
        free(o->mmproj_auto_owned);
        return src;
    }

    // cli_wm outlives the engine that points at it
    wm_state cli_wm = { .key = wm_on ? &wmk : NULL };
    if (!cli_engine_setup(o, rt, wm_on, &cli_wm)) rc = 1;
    else if (o->replay_train) rc = run_replay_train(o, rt, &rp, tmpl_override, load_path);
    else if (o->train_path || o->dpo_path) rc = run_train(o, rt, tmpl_override, load_path);
    else if (o->verify_path) {
        rc = run_verify_replay(o, rt, &vr, load_path);
        free(vr.micro);   // R3.72: the tiled schedule, on every exit of the replay
        vr.micro = NULL;
    }
    else if (detect_text) rc = run_detect_text(o, rt, &wmk, detect_text);
    else if (o->decide_path) rc = run_decide(o, rt);
    else if (o->systemone_path) rc = run_systemone(o, rt);
    else if (o->score) rc = run_score(o, rt, load_path);
    else if (o->doctor) rc = run_doctor(o, rt, tmpl_override);
    else if (o->bench_json) rc = run_bench(o, rt);
    else if (o->resume_path) rc = run_resume(o, rt, simg, load_path);
    else if (!o->interactive) rc = run_oneshot(o, rt, load_path, wm_on, &wmk, &cli_wm, tmpl_override);
    else rc = run_chat(o, rt, tmpl_override);
    // Every failure from here on frees what the success paths free. Written
    // once so a new error return cannot forget it, and so `make debug` is the
    // leak gate the comment on cli_cleanup claims it is: measured under
    // LeakSanitizer on Linux before this, an unreadable --json-schema leaked
    // 237,668 bytes in 19 allocations and an over-long prompt 30,186 in 21,
    // while the successful run was clean.
    cli_cleanup(&rt->e, rt->toks, &rt->tok, &rt->m);
    runner_vision_free(vis_loaded);
    free(o->mmproj_auto_owned);
    return rc;
}

// R3.84: opt-in routes retired because their own records showed no gain or a
// loss; R25.5: the derived-K cache layout's two switches. Setting any of these
// prints one notice on stderr and changes nothing.
// R6.162: and a RUNNER_ variable no source reads prints one warning naming it.
static void warn_retired_switches(void) {
    static const struct { const char *name; const char *why; } retired[] = {
        { "RUNNER_METAL_MOE_EM", "retired in R3.84 (measured 3 to 4% slower)" },
        { "RUNNER_METAL_TENSOR", "retired in R3.84 (measured parity only on M5)" },
        { "RUNNER_CPU_I8", "retired in R3.84 (no format cleared the 0/64 bar with a gain worth taking: +7.8% and +1.0% decode failed it, and the one that passed gained +1.0%)" },
        { "RUNNER_PREFETCH", "retired in R3.84 (load-time WILLNEED sweep measured slower or flat)" },
        // R25.5: the derived-K cache layout is gone, so every layer stores its K
        // rows and a gemma-4 K cache is its full size again
        { "RUNNER_TIEDV", "retired in R25.5 (the derived-K cache layout is gone; every layer stores its K rows)" },
        { "RUNNER_TIEDV_CHECK", "retired in R25.5 with the derived-K cache layout it checked" },
    };
    for (size_t i = 0; i < sizeof(retired) / sizeof(*retired); i++) {
        const char *v = getenv(retired[i].name);
        if (v && *v)
            fprintf(stderr, "notice: %s is %s; setting it has no effect\n",
                    retired[i].name, retired[i].why);
    }
    // R6.162: every other RUNNER_ variable no source reads, named once and
    // ignored (runner_switch_known; such a name leaves the route hash and a
    // training record alone). A retired name has its notice above.
    for (char **e = TRAIN_ENVIRON; e && *e; e++) {
        const char *eq = strchr(*e, '=');
        if (!eq || runner_switch_known(*e, (size_t)(eq - *e))) continue;
        bool is_retired = false;
        for (size_t i = 0; i < sizeof(retired) / sizeof(*retired); i++)
            if (strlen(retired[i].name) == (size_t)(eq - *e) && !strncmp(retired[i].name, *e, (size_t)(eq - *e)))
                is_retired = true;
        if (!is_retired) {   // the name is the caller's string: printed through the safe printer
            fputs("warning: ", stderr);
            envelope_print_safe(stderr, *e, (size_t)(eq - *e), "?", false);
            fputs(" is not a Runner switch; ignored\n", stderr);
        }
    }
}

// R4.48.70, a test seam: RUNNER_TEST_DRIVER_LOADS=1 prints, at exit, how
// often this process tried to load the GPU driver, so a test can hold a
// --gpu off run at zero on any host, one without a driver included.
static void report_driver_loads(void) {
    fprintf(stderr, "test: driver load attempts %lu\n", gpu_driver_load_attempts());
}

int main(int argc, char **argv) {
    if (getenv("RUNNER_TEST_DRIVER_LOADS")) atexit(report_driver_loads);
    // before anything reads argv or the environment: on Windows both arrive
    // in the ANSI code page unless the manifest made that UTF-8 (compat.h)
    plat_utf8_startup(&argc, &argv);
    // runner derive orchestrates the other modes as sub-runs of this binary
    if (argc >= 2 && !strcmp(argv[1], "derive")) return derive_main(argc - 1, argv + 1);
    int sub = cli_expand_subcommand(&argc, &argv);
    if (sub >= 0) {
        free(cli_argv_owned);
        return sub;
    }
    warn_retired_switches();
    char *owned_prompt = NULL;
    session_image simg;
    memset(&simg, 0, sizeof simg);
    int rc = cli_main(argc, argv, &owned_prompt, &simg);
    free(owned_prompt);
    session_image_free(&simg);   // a no-op when the resume already released it
    // Expanded vectors own only the pointer array; their entries borrow
    // startup arguments or static flag spellings.
    free(cli_argv_owned);
    return rc;
}
