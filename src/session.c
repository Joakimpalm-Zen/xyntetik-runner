// Session images (R1.3). See session.h.
#include "session.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <stdio.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <direct.h>
#else
#include <unistd.h>
#endif

#include "compat.h"
#include "envelope.h"
#include "runner.h"
#include "json.h"

#ifndef O_BINARY
#define O_BINARY 0
#endif

// R3.60: version 2 carries the route identity of the rows and the scored mark.
// A reader of version 1 refuses it (it would ignore both and trust the rows);
// this reader takes version 1 too, whose rows then serve their own resume only.
#define SESS_MAGIC "runner.session.2"
#define SESS_SCHEMA "xyntetik.runner.session.v2"
#define SESS_MAGIC_V1 "runner.session.1"
#define SESS_SCHEMA_V1 "xyntetik.runner.session.v1"

// the image's bytes are built in memory and hashed as they are, then written
// once: an image is at most one KV cache plus a logits row
typedef struct { uint8_t *b; size_t n, cap; bool oom; } wbuf;

static void wput(wbuf *w, const void *p, size_t n) {
    if (w->oom) return;
    if (w->n + n > w->cap) {
        size_t cap = w->cap ? w->cap : 1 << 16;
        while (cap < w->n + n) cap *= 2;
        uint8_t *g = realloc(w->b, cap);
        if (!g) { w->oom = true; return; }
        w->b = g; w->cap = cap;
    }
    memcpy(w->b + w->n, p, n);
    w->n += n;
}

static const char *kv_type_of(const model_t *m) { return model_kv_name(m); }

const char *session_key_mismatch(const session_meta *sm, const engine *e,
                                 char *buf, size_t cap) {
    if (e->model_key == sm->model_key) return NULL;
    const model_t *m = e->m;
    // the key hashes the geometry, n_ctx and the KV flags (model_identity);
    // the image keeps the two a caller sets beside it, so name those first
    if (sm->n_ctx != m->n_ctx)
        snprintf(buf, cap, "context %d in the image, %d here: resume with -c %d",
                 sm->n_ctx, m->n_ctx, sm->n_ctx);
    else if (strcmp(sm->kv_type, kv_type_of(m))) {
        if (m->ink2 && strcmp(sm->kv_type, "f32") && strcmp(sm->kv_type, "q8"))
            snprintf(buf, cap, "KV type %s in the image, %s here: inkling2_loop only supports f32 and q8 "
                     "(images from <= 1.22.0 recorded f16 for its f32 cache and cannot be resumed on this build)",
                     sm->kv_type, kv_type_of(m));
        else
            snprintf(buf, cap, "KV type %s in the image, %s here: resume with --kv %s",
                     sm->kv_type, kv_type_of(m), sm->kv_type);
    }
    else if (sm->model_key == e->model_key_prior)   // R3.44
        snprintf(buf, cap, "an earlier runner wrote it, under the 1.15.0 recurrent layout "
                 "(state and KV rows for every layer); resume it with "
                 "RUNNER_KV_RECURRENT_ROWS=1, which keeps that layout");
    else
        snprintf(buf, cap, "the model's identity differs: its geometry, tokenizer or "
                 "file (context and KV type agree; an image written before 1.13.0 "
                 "keyed the model by its path as typed and resumes on 1.12 only; model "
                 "key %016llx in the image, %016llx here)",
                 (unsigned long long)sm->model_key, (unsigned long long)e->model_key);
    return buf;
}

bool session_write(const char *path, const engine *e, const session_meta *mt,
                   const float *logits, int n_vocab, char sha_out[65]) {
    size_t sn = engine_state_bytes(e);
    uint8_t *state = malloc(sn ? sn : 1);
    if (!state || !engine_state_save(e, state)) {
        free(state);
        fprintf(stderr, "error: session: this model's KV layout (a ring cache) "
                "cannot be imaged\n");
        return false;
    }
    sbuf h = {0};
    sb_fmt(&h, "{\"schema_version\":\"%s\",\"model\":{\"sha256\":\"%s\","
               "\"model_key\":\"%016llx\"},\"n_ctx\":%d,\"kv_type\":\"%s\","
               "\"n_prompt\":%d,\"n_tokens\":%d,\"max_new\":%d,\"generated\":%d,"
               "\"sampler\":{\"temp\":%.9g,\"top_k\":%d,\"top_p\":%.9g,"
               "\"min_p\":%.9g,\"repeat_penalty\":%.9g,\"rng\":\"%llu\"},"
               "\"constraint\":{\"json_mode\":%s,\"json_schema_sha256\":",
           SESS_SCHEMA, mt->model_sha256, (unsigned long long)mt->model_key,
           mt->n_ctx, mt->kv_type, mt->n_prompt, mt->n_tokens, mt->max_new,
           mt->generated, (double)mt->temp, mt->top_k, (double)mt->top_p,
           (double)mt->min_p, (double)mt->repeat_penalty,
           (unsigned long long)mt->rng, mt->json_mode ? "true" : "false");
    if (mt->schema_sha256[0]) sb_fmt(&h, "\"%s\"", mt->schema_sha256);
    else sb_lit(&h, "null");
    sb_fmt(&h, "},\"ignore_eos\":%s,\"runner\":\"%s\",\"binary_sha256\":\"%s\"",
           mt->ignore_eos ? "true" : "false", RUNNER_VERSION, mt->binary_sha256);
    // R3.60: the rows' route identity and the scored mark, so a loaded image
    // keeps them (the state bytes do not). Rows of no route this engine can
    // name (a resume into another route) are all marked.
    int mark = e->rows_route && e->rows_route != engine_prompt_route(e) ? 0 : e->scored_from;
    sb_fmt(&h, ",\"route\":\"%016llx\"", (unsigned long long)engine_prompt_route(e));
    if (mark == INT_MAX) sb_lit(&h, ",\"scored_from\":null}");
    else sb_fmt(&h, ",\"scored_from\":%d}", mark);
    wbuf w = {0};
    uint32_t hl = (uint32_t)h.n, nt = (uint32_t)mt->n_tokens, nv = (uint32_t)n_vocab;
    uint64_t sl = sn;
    wput(&w, SESS_MAGIC, 16);
    wput(&w, &hl, 4);
    wput(&w, h.s, h.n);
    wput(&w, &nt, 4);
    wput(&w, e->hist, sizeof(int32_t) * (size_t)mt->n_tokens);
    wput(&w, &sl, 8);
    wput(&w, state, sn);
    wput(&w, &nv, 4);
    wput(&w, logits, sizeof(float) * (size_t)n_vocab);
    free(state);
    bool ok = !w.oom && !h.failed;
    free(h.s);
    if (ok) {
        uint8_t d[32];
        envelope_data_sha256_raw(w.b, w.n, d);
        wput(&w, d, 32);
        for (int i = 0; i < 32; i++) snprintf(sha_out + 2 * i, 3, "%02x", d[i]);
        ok = !w.oom;
    }
    if (!ok) {
        free(w.b);
        fprintf(stderr, "error: session: out of memory building the image\n");
        return false;
    }
    int fd = plat_open(path, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, 0600);
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
    if (fd >= 0 && !f) close(fd);
    if (!f) {
        free(w.b);
        fprintf(stderr, "error: session: %s %s\n", path,
                errno == EEXIST ? "already exists; an image is never overwritten"
                                : "cannot be created");
        return false;
    }
    ok = fwrite(w.b, 1, w.n, f) == w.n;
    ok = (fclose(f) == 0) && ok;
    free(w.b);
    if (!ok) {
        plat_remove(path);
        fprintf(stderr, "error: session: cannot write %s\n", path);
    }
    return ok;
}

void session_image_free(session_image *img) {
    free(img->tokens);
    free(img->state);
    free(img->logits);
    memset(img, 0, sizeof *img);
}

static bool hex64(const char *s) {
    if (!s || strlen(s) != 64) return false;
    for (int i = 0; i < 64; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return false;
    return true;
}

// Whether `k` more bytes at `off` lie before the image's 32-byte trailer.
static inline bool image_holds(size_t off, size_t k, size_t n) {
    return off + k <= n - 32;
}

static bool sess_int(jv *obj, const char *key, const char *field,
                     int lo, int hi, int *out,
                     char *why_buf, size_t cap, const char **why) {
    if (jv_int_range(jv_get(obj, key), lo, hi, out)) return true;
    snprintf(why_buf, cap, "invalid or out-of-range field %s", field);
    *why = why_buf;
    return false;
}

static bool sess_float(jv *obj, const char *key, const char *field,
                       double lo, double hi, float *out,
                       char *why_buf, size_t cap, const char **why) {
    if (jv_float_range(jv_get(obj, key), lo, hi, out)) return true;
    snprintf(why_buf, cap, "invalid or out-of-range field %s", field);
    *why = why_buf;
    return false;
}

bool session_read(const char *path, session_image *img) {
    memset(img, 0, sizeof *img);
    FILE *f = plat_fopen(path, "rb");
    if (!f) { fprintf(stderr, "error: session: cannot read %s\n", path); return false; }
    uint8_t *b = NULL;
    size_t n = 0, cap = 0, got;
    uint8_t chunk[1 << 16];
    while ((got = fread(chunk, 1, sizeof chunk, f)) > 0) {
        if (n + got > cap) {
            cap = cap ? cap * 2 : 1 << 20;
            while (cap < n + got) cap *= 2;
            uint8_t *g = realloc(b, cap);
            if (!g) { free(b); fclose(f); fprintf(stderr, "error: session: out of memory\n"); return false; }
            b = g;
        }
        memcpy(b + n, chunk, got);
        n += got;
    }
    fclose(f);
    const char *why = NULL;
    char why_buf[128] = "";
    jv *h = NULL;
    size_t off = 0;
    int version = n < 16 ? 0 : !memcmp(b, SESS_MAGIC, 16) ? 2 : !memcmp(b, SESS_MAGIC_V1, 16) ? 1 : 0;
    if (n < 16 + 4 + 32 || !version) { why = "not a session image"; goto out; }
    {
        uint8_t d[32];
        envelope_data_sha256_raw(b, n - 32, d);
        if (memcmp(d, b + n - 32, 32) != 0) { why = "its SHA-256 trailer does not match its bytes"; goto out; }
        for (int i = 0; i < 32; i++) snprintf(img->sha256 + 2 * i, 3, "%02x", d[i]);
    }
    off = 16;
    uint32_t hl, nt, nv;
    uint64_t sl;
    if (!image_holds(off, 4, n)) { why = "truncated"; goto out; } memcpy(&hl, b + off, 4); off += 4;
    if (!image_holds(off, hl, n)) { why = "truncated"; goto out; }
    h = json_parse((const char *)b + off, hl);
    off += hl;
    if (!h || strcmp(jv_str(jv_get(h, "schema_version"), ""), version == 2 ? SESS_SCHEMA : SESS_SCHEMA_V1) != 0) {
        why = version == 2 ? "its header is not " SESS_SCHEMA : "its header is not " SESS_SCHEMA_V1; goto out;
    }
    session_meta *m = &img->meta;
    jv *model = jv_get(h, "model"), *smp = jv_get(h, "sampler"), *con = jv_get(h, "constraint");
    const char *msha = jv_str(jv_get(model, "sha256"), "");
    const char *mkey = jv_str(jv_get(model, "model_key"), "");
    const char *rng = jv_str(jv_get(smp, "rng"), "");
    const char *ssha = jv_str(jv_get(con, "json_schema_sha256"), "");
    const char *kv = jv_str(jv_get(h, "kv_type"), "");
    if (!hex64(msha) || strlen(mkey) != 16 || !*rng || strlen(kv) >= sizeof m->kv_type ||
        (*ssha && !hex64(ssha))) { why = "its header is malformed"; goto out; }
    snprintf(m->model_sha256, sizeof m->model_sha256, "%s", msha);
    m->model_key = strtoull(mkey, NULL, 16);
    m->rng = strtoull(rng, NULL, 10);
    snprintf(m->kv_type, sizeof m->kv_type, "%s", kv);
    snprintf(m->schema_sha256, sizeof m->schema_sha256, "%s", ssha);
    snprintf(m->binary_sha256, sizeof m->binary_sha256, "%s",
             jv_str(jv_get(h, "binary_sha256"), ""));
    if (!sess_int(h, "n_ctx", "n_ctx", INT_MIN, INT_MAX, &m->n_ctx,
                  why_buf, sizeof why_buf, &why) ||
        !sess_int(h, "n_prompt", "n_prompt", INT_MIN, INT_MAX, &m->n_prompt,
                  why_buf, sizeof why_buf, &why) ||
        !sess_int(h, "n_tokens", "n_tokens", INT_MIN, INT_MAX, &m->n_tokens,
                  why_buf, sizeof why_buf, &why) ||
        !sess_int(h, "max_new", "max_new", INT_MIN, INT_MAX, &m->max_new,
                  why_buf, sizeof why_buf, &why) ||
        !sess_int(h, "generated", "generated", INT_MIN, INT_MAX, &m->generated,
                  why_buf, sizeof why_buf, &why))
        goto out;
    // R3.60: only a version 2 image vouches for its rows (route and mark)
    jv *sf = jv_get(h, "scored_from");
    const char *route = jv_str(jv_get(h, "route"), "");
    m->route = version == 2 && strlen(route) == 16 ? strtoull(route, NULL, 16) : 0;
    int sf_val = INT_MAX;
    if (sf != NULL && sf->type != J_NULL) {
        if (!jv_int_range(sf, 0, INT_MAX, &sf_val)) {
            snprintf(why_buf, sizeof why_buf, "invalid or out-of-range field scored_from");
            why = why_buf;
            goto out;
        }
    }
    m->mark_known = version == 2 && m->route && sf != NULL;
    m->scored_from = !m->mark_known || sf->type == J_NULL ? INT_MAX : sf_val;
    if (!smp || smp->type != J_OBJ) {
        why = "invalid or out-of-range field sampler";
        goto out;
    }
    if (!sess_float(smp, "temp", "sampler.temp", 0.0, (double)FLT_MAX, &m->temp,
                    why_buf, sizeof why_buf, &why) ||
        !sess_int(smp, "top_k", "sampler.top_k", 0, INT_MAX, &m->top_k,
                  why_buf, sizeof why_buf, &why) ||
        !sess_float(smp, "top_p", "sampler.top_p", 0.0, 1.0, &m->top_p,
                    why_buf, sizeof why_buf, &why) ||
        !sess_float(smp, "min_p", "sampler.min_p", 0.0, 1.0, &m->min_p,
                    why_buf, sizeof why_buf, &why) ||
        !sess_float(smp, "repeat_penalty", "sampler.repeat_penalty", 0.0, (double)FLT_MAX,
                    &m->repeat_penalty, why_buf, sizeof why_buf, &why))
        goto out;
    jv *jm = jv_get(con, "json_mode"), *ie = jv_get(h, "ignore_eos");
    m->json_mode = jm && jm->type == J_BOOL && jm->b;
    m->ignore_eos = ie && ie->type == J_BOOL && ie->b;
    if (m->n_ctx < 1 || m->n_prompt < 1 || m->n_tokens < m->n_prompt ||
        m->n_tokens > m->n_ctx || m->generated != m->n_tokens - m->n_prompt ||
        m->max_new < m->generated) { why = "its counts are inconsistent"; goto out; }
    if (!image_holds(off, 4, n)) { why = "truncated"; goto out; } memcpy(&nt, b + off, 4); off += 4;
    if ((int)nt != m->n_tokens) { why = "its token count disagrees with its header"; goto out; }
    if (!image_holds(off, 4 * (size_t)nt, n)) { why = "truncated"; goto out; }
    img->tokens = malloc(4 * (size_t)nt);
    if (!img->tokens) { why = "out of memory"; goto out; }
    memcpy(img->tokens, b + off, 4 * (size_t)nt); off += 4 * (size_t)nt;
    if (!image_holds(off, 8, n)) { why = "truncated"; goto out; } memcpy(&sl, b + off, 8); off += 8;
    if (sl > (uint64_t)1 << 40) { why = "its state is implausibly large"; goto out; }
    if (!image_holds(off, (size_t)sl, n)) { why = "truncated"; goto out; }
    img->state = malloc((size_t)sl ? (size_t)sl : 1);
    if (!img->state) { why = "out of memory"; goto out; }
    memcpy(img->state, b + off, (size_t)sl); off += (size_t)sl;
    img->state_n = (size_t)sl;
    if (!image_holds(off, 4, n)) { why = "truncated"; goto out; } memcpy(&nv, b + off, 4); off += 4;
    if (!image_holds(off, 4 * (size_t)nv, n)) { why = "truncated"; goto out; }
    img->logits = malloc(nv ? 4 * (size_t)nv : 1);
    if (!img->logits) { why = "out of memory"; goto out; }
    memcpy(img->logits, b + off, 4 * (size_t)nv); off += 4 * (size_t)nv;
    img->n_vocab = (int)nv;
    if (off != n - 32) why = "it has bytes after its last section";
out:
    jv_free(h);
    free(b);
    if (why) {
        fprintf(stderr, "error: session: %s: %s\n", path, why);
        session_image_free(img);
        return false;
    }
    return true;
}


bool session_run(engine *e, float *logits, int stop_at, gen_cb cb, void *ud,
                 const float **last) {
    int32_t tok;
    int pos;
    while (stop_at <= 0 || e->gen_count < stop_at) {
        if (engine_gen_step(e, logits, cb, ud, &tok, &pos) != ENGINE_STEP_MORE) break;
        logits = model_forward(e->m, tok, pos);
        if (!logits) {
            // a device failure says so (model_forward_failed); anything else is the allocation
            if (model_forward_failed(e->m)) e->fwd_failed = true;
            else e->oom = true;
            break;
        }
    }
    e->pending_pos = -1;
    *last = logits;
    return logits && !e->hit_stop && !e->oom && !e->fwd_failed;
}

bool session_image_write(const char *path, const engine *e, const char *model_path,
                   const char *model_sha256, const char *binary_sha256,
                   const float *logits, int n_prompt, int max_new,
                   bool json_mode, bool ignore_eos, const char *schema_sha256,
                   char sha_out[65]) {
    session_meta mt;
    memset(&mt, 0, sizeof mt);
    if (model_sha256 && strlen(model_sha256) == 64) {
        memcpy(mt.model_sha256, model_sha256, 65);
    } else if (!envelope_file_sha256(model_path, mt.model_sha256)) {
        fprintf(stderr, "error: session: cannot hash %s\n", model_path);
        return false;
    }
    if (binary_sha256 && strlen(binary_sha256) == 64) {
        memcpy(mt.binary_sha256, binary_sha256, 65);
    } else {
        char *exe = plat_executable_path();
        if (exe) envelope_file_sha256(exe, mt.binary_sha256);
        free(exe);
    }
    if (schema_sha256 && *schema_sha256)
        snprintf(mt.schema_sha256, sizeof mt.schema_sha256, "%s", schema_sha256);
    const model_t *m = e->m;
    mt.model_key = e->model_key;
    mt.n_ctx = m->n_ctx;
    snprintf(mt.kv_type, sizeof mt.kv_type, "%s", kv_type_of(m));
    mt.n_prompt = n_prompt;
    mt.n_tokens = e->pos;
    mt.max_new = max_new;
    mt.generated = e->gen_count;
    mt.temp = e->smp->temp; mt.top_k = e->smp->top_k; mt.top_p = e->smp->top_p;
    mt.min_p = e->smp->min_p; mt.repeat_penalty = e->smp->repeat_penalty;
    // A greedy generation never draws from the rng, and an unseeded run's
    // rng is the wall clock: recorded, it made two images of the same greedy
    // state differ whenever the runs straddled a second. The image holds no
    // timestamp, so a state that does not include the rng does not carry it.
    mt.rng = e->smp->temp > 0 ? e->smp->rng : 0;
    mt.json_mode = json_mode;
    mt.ignore_eos = ignore_eos;
    return session_write(path, e, &mt, logits, m->n_vocab, sha_out);
}


static char g_sessions_dir[1024];

bool sessions_configure(const char *dir) {
    if (!dir || !*dir || strlen(dir) >= sizeof g_sessions_dir - 80) {
        fprintf(stderr, "error: --sessions: a directory path is needed\n");
        return false;
    }
    if (plat_mkdir(dir, 0700) != 0 && errno != EEXIST) {
        fprintf(stderr, "error: --sessions %s: %s\n", dir, strerror(errno));
        return false;
    }
    snprintf(g_sessions_dir, sizeof g_sessions_dir, "%s", dir);
    return true;
}

const char *sessions_dir(void) {
    return g_sessions_dir[0] ? g_sessions_dir : NULL;
}

void session_restore_mark(engine *e, const session_meta *m) {
    // the image's mark holds only for its own route: resumed into another, its
    // rows serve that resume and are of unknown provenance after (the load's 0)
    if (!m->mark_known || m->route != engine_prompt_route(e)) return;
    e->scored_from = m->scored_from < 0 ? 0 : m->scored_from;
    e->rows_route = m->route;
}
