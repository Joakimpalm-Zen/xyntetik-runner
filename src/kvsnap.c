// Signed KV snapshots (R1.12.1, R1.12.2). See kvsnap.h.
#include <stdatomic.h>
#include "kvsnap.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>

#include "envelope.h"
#include "provenance.h"
#include "receipts.h"
#include "runner.h"

#define KS_SCHEMA "xyntetik.runner.kv_snapshot.v1"
// the largest manifest or receipt a snapshot directory is read back from
#define KS_MAX_FILE (16u << 20)
// the runner.prefix.v1 layout: magic, entry count, then the entry's model
// key, token count and KV size before its token ids
#define KS_TOKENS_AT (16 + 4 + 8 + 4 + 8)

static struct {
    bool on;
    char dir[1024];
    char sign_key[1024];
    // The key a loaded manifest must be signed with (R1.12.3): --trust-key,
    // else this server's own --sign-key. Hex of the public key, or
    // "sha256:" + the hex digest of its bytes; "" = no anchor.
    char trust[SIGN_PUBHEX_CAP + 8];
    pthread_mutex_t mu;   // one writer at a time: names are checked then made
    // R3.62: preamble snapshots, off unless auto_min > 0
    int       auto_min;
    long long auto_cap;   // bytes of "pre-" .kv files kept
} KS = { .mu = PTHREAD_MUTEX_INITIALIZER };

static bool hex_eq(const char *a, const char *b) {
    for (; *a && *b; a++, b++) {
        char x = *a >= 'A' && *a <= 'F' ? (char)(*a + 32) : *a;
        char y = *b >= 'A' && *b <= 'F' ? (char)(*b + 32) : *b;
        if (x != y) return false;
    }
    return !*a && !*b;
}

// Is `pub` (hex) the trusted key? The forms --verify's --trust-key takes.
static bool trusted_key(const char *pub) {
    if (strncmp(KS.trust, "sha256:", 7) != 0) return hex_eq(KS.trust, pub);
    uint8_t pkb[SIGN_PK_MAX];
    size_t hn = strlen(pub);
    if (hn % 2 || hn / 2 > sizeof pkb) return false;
    for (size_t i = 0; i < hn / 2; i++) {
        unsigned v = 0;
        if (sscanf(pub + 2 * i, "%2x", &v) != 1) return false;
        pkb[i] = (uint8_t)v;
    }
    char digest[65];
    envelope_data_sha256(pkb, hn / 2, digest);
    return hex_eq(KS.trust + 7, digest);
}

bool kvsnap_configure(const char *dir, const char *sign_key, const char *trust_key) {
    KS.on = false;
    KS.trust[0] = 0;
    if (trust_key && strlen(trust_key) >= sizeof KS.trust) {
        fprintf(stderr, "error: --kv-snapshots: --trust-key is not a public key "
                "or sha256:<digest>\n");
        return false;
    }
    if (trust_key && *trust_key) snprintf(KS.trust, sizeof KS.trust, "%s", trust_key);
    if (!dir || !*dir || strlen(dir) >= sizeof KS.dir) {
        fprintf(stderr, "error: --kv-snapshots needs a directory\n");
        return false;
    }
    snprintf(KS.dir, sizeof KS.dir, "%s", dir);
    size_t n = strlen(KS.dir);
    while (n > 1 && (KS.dir[n - 1] == '/' || KS.dir[n - 1] == '\\')) KS.dir[--n] = 0;
    if (plat_mkdir(KS.dir, 0700) != 0 && errno != EEXIST) {
        fprintf(stderr, "error: --kv-snapshots: cannot create %s\n", KS.dir);
        return false;
    }
    KS.sign_key[0] = 0;
    if (sign_key && *sign_key) {
        signkey k;
        if (!signkey_load(sign_key, &k)) {
            fprintf(stderr, "error: --kv-snapshots: cannot load signing key %s\n",
                    sign_key);
            return false;
        }
        // a server that signs its snapshots trusts its own key by default:
        // without an anchor a manifest was only held to the key it named,
        // so an unsigned one, or one signed by anyone, loaded as well
        if (!KS.trust[0])
            for (size_t i = 0; i < k.pk_n && 2 * i + 2 < sizeof KS.trust; i++)
                snprintf(KS.trust + 2 * i, 3, "%02x", k.pk[i]);
        memset(&k, 0, sizeof k);
        snprintf(KS.sign_key, sizeof KS.sign_key, "%s", sign_key);
    }
    KS.on = true;
    fprintf(stderr, "kv snapshots: %s (%s manifests; loads %s)\n", KS.dir,
            KS.sign_key[0] ? "signed" : "unsigned",
            KS.trust[0] ? "only manifests signed by the trusted key"
                        : "any manifest that verifies against the key it names");
    return true;
}

static bool fail(kvsnap_err *err, int status, const char *code, const char *fmt, ...)
    RUNNER_PRINTF(4, 5);
static bool fail(kvsnap_err *err, int status, const char *code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err->msg, sizeof err->msg, fmt, ap);
    va_end(ap);
    err->status = status;
    err->code = code;
    return false;
}

static bool auto_shape(const char *s, const char *suffix);   // R3.62, below
static bool auto_remove_pair(const char *name);               // R3.62, below

// a snapshot name is a plain file stem: [A-Za-z0-9._-], 1..64, no leading dot
static bool name_ok(const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n < 1 || n > 64 || s[0] == '.') return false;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-'))
            return false;
    }
    return true;
}

static bool exists(const char *path) {
    FILE *f = plat_fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

// the chain object of a record recomputes over the bytes before it
static bool chain_ok(const char *buf, size_t n, char hash_out[65]) {
    const char *c = NULL;
    for (const char *p = buf; (p = strstr(p, ",\"chain\":")) != NULL; p++) c = p;
    if (!c) return false;
    jv *j = json_parse(buf, n);
    const char *h = jv_str(jv_get(jv_get(j, "chain"), "hash"), "");
    char want[65];
    envelope_data_sha256(buf, (size_t)(c - buf), want);
    bool ok = strlen(h) == 64 && strcmp(h, want) == 0;
    if (ok) memcpy(hash_out, want, 65);
    jv_free(j);
    return ok;
}

static const char *kv_type_of(const model_t *m) { return model_kv_name(m); }

// slot_n > 0: the entry is rows [0, slot_n) of the slot (R3.62), not a pinned
// context, and `ctx` is only the snapshot's name
static bool save_one(const engine *e, const char *ctx, int slot_n, jv *req, sbuf *out,
                     kvsnap_err *err) {
    if (!KS.on)
        return fail(err, 400, "snapshots_off", "KV snapshots are off: start the "
                    "server with --kv-snapshots DIR");
    if (e && e->m && model_qsa_state_live(e->m))
        return fail(err, 409, "context_unsupported", "KV snapshots are refused while "
                    "a Qwen4 sparse-attention index lives beside the KV rows");
    const char *name = jv_str(jv_get(req, "name"), ctx);
    if (!name_ok(name))
        return fail(err, 400, "invalid_value", "a snapshot name is 1 to 64 "
                    "characters of [A-Za-z0-9._-], not starting with a dot");
    // R3.62: that shape is the server's own, kept under a cap it enforces
    if (slot_n <= 0 && auto_shape(name, ""))
        return fail(err, 400, "invalid_value", "\"pre-\" and 32 hex digits is the "
                    "name of a preamble snapshot the server writes itself; choose another");
    // the producer: a receipt this server wrote, whose chain recomputes
    const char *rfile = jv_str(jv_get(req, "receipt"), NULL);
    char rchain[65] = "";
    if (rfile) {
        char rpath[1200];
        if (!receipts_record_path(rfile, rpath, sizeof rpath))
            return fail(err, 400, "invalid_value", "receipt must name a "
                        "receipt-<sequence>.json this server writes (--receipts)");
        size_t rn = 0;
        char *rb = plat_read_file(rpath, KS_MAX_FILE, &rn);
        if (!rb) return fail(err, 404, "receipt_not_found", "no receipt %s", rfile);
        bool ok = chain_ok(rb, rn, rchain);
        free(rb);
        if (!ok)
            return fail(err, 409, "receipt_invalid", "receipt %s does not "
                        "recompute its own chain hash", rfile);
    }
    char mhex[65], bhex[65];
    if (!provenance_digests(mhex, bhex))
        return fail(err, 409, "model_digest_unavailable", "the served model's "
                    "digest is unavailable; a snapshot must name it");
    char kvpath[1200], manpath[1200];
    snprintf(kvpath, sizeof kvpath, "%s/%s.kv", KS.dir, name);
    snprintf(manpath, sizeof manpath, "%s/%s.kv.json", KS.dir, name);
    pthread_mutex_lock(&KS.mu);
    bool ok = false;
    sbuf m = {0};
    do {
        if (exists(kvpath) || exists(manpath)) {
            fail(err, 409, "snapshot_exists", "a snapshot named %s already "
                 "exists; it is never overwritten", name);
            break;
        }
        char kv_tmp[1300] = "";
        int n = slot_n > 0 ? prefix_slot_stage(e, slot_n, kvpath, kv_tmp, sizeof kv_tmp)
                           : prefix_context_stage(ctx, kvpath, kv_tmp, sizeof kv_tmp);
        if (slot_n > 0 && n == PFX_CTX_UNSUPPORTED) {
            fail(err, 409, "context_unsupported", "this model's KV has no "
                 "contiguous prefix to write (a ring or recurrent layout)");
            break;
        }
        if (slot_n > 0 && n == PFX_CTX_MISMATCH) {
            fail(err, 409, "context_mismatch", "the slot no longer holds the preamble");
            break;
        }
        if (n == PFX_CTX_UNKNOWN || n == PFX_CTX_BADNAME) {
            fail(err, 404, "context_not_found", "no context \"%s\" is pinned "
                 "(POST /v1/runner/contexts)", ctx);
            break;
        }
        if (n < 0) {
            fail(err, 500, "snapshot_write_failed", "cannot write %s.kv", name);
            break;
        }
        // describe the staged .kv file as written before touching either destination:
        // its digest, and the ids it carries
        char kvhex[65], thex[65];
        size_t kn = 0;
        if (!envelope_file_sha256(kv_tmp, kvhex)) {
            plat_remove(kv_tmp);
            fail(err, 500, "snapshot_write_failed", "cannot read back %s.kv", name);
            break;
        }
        FILE *f = plat_fopen(kv_tmp, "rb");
        int32_t *toks = malloc(sizeof(int32_t) * (size_t)n);
        // The size through plat_file_size: ftell's long is 32 bits on Windows,
        // and the KV of a long context passes 2 GiB (a 14B model's does near
        // 11,000 tokens), where the manifest's kv_bytes came out wrong.
        uint64_t kbytes = 0;
        bool tok_ok = f && toks && plat_file_size(f, &kbytes) &&
                      fseek(f, KS_TOKENS_AT, SEEK_SET) == 0 &&
                      fread(toks, sizeof(int32_t), (size_t)n, f) == (size_t)n;
        if (f) fclose(f);
        kn = (size_t)kbytes;
        if (tok_ok) envelope_data_sha256(toks, sizeof(int32_t) * (size_t)n, thex);
        free(toks);
        if (!tok_ok) {
            plat_remove(kv_tmp);
            fail(err, 500, "snapshot_write_failed", "cannot read back %s.kv", name);
            break;
        }
        char utc[32];
        time_t now = time(NULL);
        struct tm g;
#ifdef _WIN32
        gmtime_s(&g, &now);
#else
        gmtime_r(&now, &g);
#endif
        strftime(utc, sizeof utc, "%Y-%m-%dT%H:%M:%SZ", &g);
        sb_fmt(&m, "{\"schema_version\":\"%s\",\"name\":\"%s\",\"context\":\"",
               KS_SCHEMA, name);
        sb_esc(&m, ctx, strlen(ctx));
        sb_fmt(&m, "\",\"kv_file\":\"%s.kv\",\"kv_sha256\":\"%s\",\"kv_bytes\":%zu,"
                   "\"tokens\":%d,\"token_sha256\":\"%s\",\"model\":{\"sha256\":"
                   "\"%s\",\"model_key\":\"%016llx\"},\"kv_type\":\"%s\","
                   "\"n_ctx\":%d,\"binary_sha256\":\"%s\",\"runner\":\"%s\","
                   "\"producer\":{\"receipt\":",
               name, kvhex, kn, n, thex, mhex,
               (unsigned long long)e->model_key, kv_type_of(e->m), e->m->n_ctx,
               bhex, RUNNER_VERSION);
        if (rfile) sb_fmt(&m, "{\"file\":\"%s\",\"chain_hash\":\"%s\"}", rfile, rchain);
        else sb_lit(&m, "null");
        sb_fmt(&m, "},\"created_utc\":\"%s\"", utc);
        if (m.failed) {
            plat_remove(kv_tmp);
            fail(err, 500, "out_of_memory", "out of memory");
            break;
        }
        // Stage and sign/chain the manifest partial before acquiring the lock.
        char man_tmp[1300] = "";
        if (!kvsnap_stage_manifest_file(manpath, m.s, m.n, KS.sign_key,
                                        man_tmp, sizeof man_tmp)) {
            plat_remove(kv_tmp);
            fail(err, 500, "snapshot_write_failed", "cannot write %s.kv.json", name);
            break;
        }
        size_t mn = 0;
        char *mb = plat_read_file(man_tmp, KS_MAX_FILE, &mn);
        char mchain[65] = "";
        bool mok = mb && chain_ok(mb, mn, mchain);
        free(mb);
        if (!mok) {
            plat_remove(man_tmp);
            plat_remove(kv_tmp);
            fail(err, 500, "snapshot_write_failed", "the manifest written does "
                 "not recompute");
            break;
        }
        int prc = plat_publish_pair(kv_tmp, kvpath, man_tmp, manpath,
                                    true, NULL, NULL);
        if (prc == -2) {
            fail(err, 409, "snapshot_exists", "a snapshot named %s already "
                 "exists; it is never overwritten", name);
            break;
        }
        if (prc != 0) {
            fail(err, 500, "snapshot_write_failed", "cannot write %s.kv.json", name);
            break;
        }
        sb_fmt(out, "{\"object\":\"runner.kv_snapshot\",\"name\":\"%s\","
                    "\"context\":\"", name);
        sb_esc(out, ctx, strlen(ctx));
        sb_fmt(out, "\",\"tokens\":%d,\"kv_sha256\":\"%s\",\"kv_bytes\":%zu,"
                    "\"manifest_chain_hash\":\"%s\",\"signed\":%s}",
               n, kvhex, kn, mchain, KS.sign_key[0] ? "true" : "false");
        ok = true;
        fprintf(stderr, "kv snapshot %s: context %s, %d tokens, kv sha256 %.16s\n",
                name, ctx, n, kvhex);
    } while (0);
    pthread_mutex_unlock(&KS.mu);
    free(m.s);
    return ok;
}

bool kvsnap_save(const engine *e, const char *ctx, jv *req, sbuf *out,
                 kvsnap_err *err) {
    return save_one(e, ctx, 0, req, out, err);
}

// slot: the snapshot's rows become the slot's own (R3.62) instead of a pinned
// context named `id`; what it started from is kept for the turn's receipt
static bool load_one(engine *e, const char *id, const char *name, bool slot, sbuf *out,
                     kvsnap_err *err) {
    if (!KS.on)
        return fail(err, 400, "snapshots_off", "KV snapshots are off: start the "
                    "server with --kv-snapshots DIR");
    if (e && e->m && model_qsa_state_live(e->m))
        return fail(err, 409, "context_unsupported", "KV snapshots are refused while "
                    "a Qwen4 sparse-attention index lives beside the KV rows");
    if (!name_ok(name))
        return fail(err, 400, "invalid_value", "snapshot must name a snapshot in "
                    "the --kv-snapshots directory ([A-Za-z0-9._-], 1 to 64)");
    char kvpath[1200], manpath[1200];
    snprintf(kvpath, sizeof kvpath, "%s/%s.kv", KS.dir, name);
    snprintf(manpath, sizeof manpath, "%s/%s.kv.json", KS.dir, name);
    size_t mn = 0;
    char *mb = plat_read_file(manpath, KS_MAX_FILE, &mn);
    if (!mb) return fail(err, 404, "snapshot_not_found", "no snapshot %s", name);
    jv *man = json_parse(mb, mn);
    char mchain[65] = "";
    char pub[SIGN_PUBHEX_CAP] = "";
    bool ok = false;
    do {
        // the manifest first: it is the claim everything else is held to
        receipt_sig_state rs = RSIG_MALFORMED;
        if (!man || strcmp(jv_str(jv_get(man, "schema_version"), ""), KS_SCHEMA) ||
            !chain_ok(mb, mn, mchain) ||
            (rs = receipt_signature_check(mb, mn, pub)) == RSIG_BAD ||
            rs == RSIG_MALFORMED ||
            strcmp(jv_str(jv_get(man, "name"), ""), name) != 0) {
            fail(err, 409, "snapshot_record_invalid", "the manifest of %s does not "
                 "recompute its chain hash or verify its signature", name);
            break;
        }
        if (rs != RSIG_OK) pub[0] = 0;
        if (KS.trust[0] && (rs != RSIG_OK || !trusted_key(pub))) {
            fail(err, 409, "snapshot_untrusted", "snapshot %s is %s; this "
                 "server loads only snapshots signed by its trusted key "
                 "(--trust-key, else its own --sign-key)", name,
                 rs == RSIG_OK ? "signed by another key" : "unsigned");
            break;
        }
        char want_file[80];
        snprintf(want_file, sizeof want_file, "%s.kv", name);
        const char *kvsha = jv_str(jv_get(man, "kv_sha256"), "");
        if (strcmp(jv_str(jv_get(man, "kv_file"), ""), want_file) != 0 ||
            strlen(kvsha) != 64) {
            fail(err, 409, "snapshot_record_invalid", "the manifest of %s names "
                 "no KV file of its own", name);
            break;
        }
        char have[65];
        if (!envelope_file_sha256(kvpath, have)) {
            fail(err, 404, "snapshot_not_found", "the KV file of snapshot %s is "
                 "missing", name);
            break;
        }
        if (strcmp(have, kvsha) != 0) {
            fail(err, 409, "snapshot_digest_mismatch", "%s.kv is not the file its "
                 "manifest names (sha256 %.16s..., manifest %.16s...)", name,
                 have, kvsha);
            break;
        }
        char mhex[65], bhex[65];
        if (!provenance_digests(mhex, bhex)) {
            fail(err, 409, "model_digest_unavailable", "the served model's digest "
                 "is unavailable, so the snapshot's model cannot be checked");
            break;
        }
        const char *msha = jv_str(jv_get(jv_get(man, "model"), "sha256"), "");
        if (strcmp(msha, mhex) != 0) {
            fail(err, 409, "snapshot_model_mismatch", "snapshot %s was made with "
                 "model sha256 %.16s..., this server serves %.16s...", name,
                 msha, mhex);
            break;
        }
        const char *kt = jv_str(jv_get(man, "kv_type"), "");
        if (strcmp(kt, kv_type_of(e->m)) != 0) {
            fail(err, 409, "snapshot_kv_type_mismatch", "snapshot %s holds %s KV, "
                 "this server's cache is %s (--kv)", name, kt, kv_type_of(e->m));
            break;
        }
        int snap_n = 0, snap_ctx = 0;
        jv *nctx_v = jv_get(man, "n_ctx");
        if (!jv_int_range(jv_get(man, "tokens"), 0, INT_MAX, &snap_n) ||
            (nctx_v && nctx_v->type != J_NULL && !jv_int_range(nctx_v, 1, INT_MAX, &snap_ctx))) {
            fail(err, 409, "snapshot_record_invalid", "the manifest of %s has an "
                 "invalid tokens or n_ctx field", name);
            break;
        }
        if (snap_n >= e->m->n_ctx) {
            fail(err, 409, "snapshot_model_mismatch",
                 "snapshot %s holds %d tokens (saved at context %d), which does not fit "
                 "this server's context (%d)",
                 name, snap_n, snap_ctx > 0 ? snap_ctx : snap_n, e->m->n_ctx);
            break;
        }
        char origin[256];
        snprintf(origin, sizeof origin, "{\"name\":\"%s\",\"kv_sha256\":\"%s\","
                 "\"manifest_chain_hash\":\"%s\"}", name, kvsha, mchain);
        int n = slot ? prefix_slot_import(e, kvpath)
                     : prefix_context_import(e, id, kvpath, origin);
        if (slot && n > 0) {
            // on the slot, not here: another slot loading another preamble
            // must not take this turn's snapshot out of its receipt
            snprintf(e->snap_name, sizeof e->snap_name, "%s", name);
            snprintf(e->snap_origin, sizeof e->snap_origin, "%s", origin);
            // R3.60: only an automatic preamble snapshot loads into a slot, and
            // its name carries this release's salt and the arithmetic class,
            // while its writer (prefix_slot_export) refuses scored rows: its
            // rows are a prompt's prefill pass of this class, not of the
            // unknown provenance a load gives (engine_state_load)
            e->scored_from = INT_MAX;
            e->rows_route = engine_prompt_route(e);
        }
        if (n == PFX_CTX_MISMATCH) {
            fail(err, 409, "snapshot_model_mismatch", "snapshot %s was made for "
                 "another model key or context length than this engine's", name);
            break;
        }
        if (n == PFX_CTX_PRIOR) {
            fail(err, 409, "snapshot_kv_layout", "snapshot %s was made by an earlier runner, "
                 "under the 1.15.0 recurrent layout (state and KV rows for every layer); "
                 "import it with RUNNER_KV_RECURRENT_ROWS=1, which keeps that layout", name);
            break;
        }
        if (n == PFX_CTX_NOSPACE) {
            fail(err, 507, "context_budget", "the prefix-cache budget cannot hold "
                 "this context beside the ones already pinned");
            break;
        }
        if (n == PFX_CTX_UNSUPPORTED) {
            fail(err, 409, "context_unsupported", "this model cannot fork a "
                 "pinned prefix (a ring KV layout)");
            break;
        }
        if (n < 0) {
            fail(err, 409, "snapshot_corrupt", "%s.kv is not one whole "
                 "runner.prefix.v1 entry", name);
            break;
        }
        sb_lit(out, "{\"object\":\"runner.context\",\"id\":\"");
        sb_esc(out, id, strlen(id));
        sb_fmt(out, "\",\"tokens\":%d,\"bytes\":%zu,\"snapshot\":{\"name\":\"%s\","
                    "\"kv_sha256\":\"%s\",\"manifest_chain_hash\":\"%s\","
                    "\"signed_by\":", n, prefix_cache_entry_bytes(e->m, n), name,
               kvsha, mchain);
        if (pub[0]) sb_fmt(out, "\"%s\"}}", pub);
        else sb_lit(out, "null}}");
        ok = true;
        fprintf(stderr, "kv snapshot %s: loaded as context %s (%d tokens)\n",
                name, id, n);
    } while (0);
    jv_free(man);
    free(mb);
    return ok;
}

bool kvsnap_load(const engine *e, const char *id, const char *name, sbuf *out,
                 kvsnap_err *err) {
    return load_one((engine *)e, id, name, false, out, err);   // a pin does not write e
}

// ---------------------------------------------- preamble snapshots (R3.62)

bool kvsnap_auto_configure(const char *arg) {
    if (!KS.on) {
        fprintf(stderr, "error: --kv-snapshots-auto keeps its snapshots in the "
                "--kv-snapshots directory; name one\n");
        return false;
    }
    char *end = NULL;
    long min = strtol(arg, &end, 10);
    double mb = 8192;
    if (end && *end == ':') mb = strtod(end + 1, &end);
    if (!end || *end || end == arg || min < 16 || min > 1000000 || !(mb > 0) || mb > 1e7) {
        fprintf(stderr, "error: --kv-snapshots-auto takes TOKENS[:MB]: the shortest "
                "preamble to keep (16 or more tokens) and the megabytes of preamble "
                "snapshots to keep (8192 unless given), not \"%s\"\n", arg);
        return false;
    }
    KS.auto_min = (int)min;
    KS.auto_cap = (long long)(mb * 1048576.0);
    fprintf(stderr, "kv snapshots: a preamble of %d tokens or more is written after a cold "
            "prefill and loaded on a cold start (up to %.4g MB kept)\n", KS.auto_min, mb);
    return true;
}

bool kvsnap_auto_on(void) { return KS.on && KS.auto_min > 0; }

void kvsnap_auto_declined(int why, const char *detail) {
    static atomic_flag said[KVSNAP_NO_N] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (why < 0 || why >= KVSNAP_NO_N || atomic_flag_test_and_set(&said[why])) return;
    if (why == KVSNAP_NO_RECURRENT)
        fprintf(stderr, "kv snapshots: no preamble snapshot is kept for this model: it has "
                "recurrent layers, whose state belongs to one position, so a preamble "
                "cannot be cut out of a longer prompt\n");
    else if (why == KVSNAP_NO_BOUNDARY)
        fprintf(stderr, "kv snapshots: no preamble snapshot is kept under the chat template "
                "%s: it does not write the system message as the first bytes of the "
                "prompt, so there is no preamble to keep\n", detail ? detail : "in use");
    else
        fprintf(stderr, "kv snapshots: no preamble snapshot is kept under the chat template "
                "%s with this tokenizer: the system message's last bytes and the next "
                "message's first are one token, so its tokens are not the prompt's "
                "first tokens\n", detail ? detail : "in use");
}
int  kvsnap_auto_min(void) { return KS.auto_min; }

void kvsnap_auto_name(const engine *e, const int32_t *toks, int n,
                      char out[KVSNAP_AUTO_NAME]) {
    // the model key first: the same tokens under another model, context
    // length or KV type are another preamble
    size_t nb = sizeof(uint64_t) + sizeof(int32_t) * (size_t)n;
    uint8_t *buf = malloc(nb);
    char hex[65] = "";
    if (buf) {
        // R3.60: a preamble's rows are a prompt's prefill pass, which no longer
        // depends on -b; a snapshot written before it holds the old rows, so
        // its name is not this one and it is never loaded (it ages out of the
        // directory as the trim takes it). Named snapshots are not salted:
        // loading one is an explicit resume.
        uint64_t key = e->model_key ^ 0x5233362e36302e31ull ^ engine_prompt_route(e);   // "R36.60.1", and the route
        memcpy(buf, &key, sizeof(uint64_t));
        memcpy(buf + sizeof(uint64_t), toks, sizeof(int32_t) * (size_t)n);
        envelope_data_sha256(buf, nb, hex);
        free(buf);
    }
    snprintf(out, KVSNAP_AUTO_NAME, "pre-%.32s", hex);
    if (!hex[0]) out[0] = 0;   // out of memory: no name, no snapshot
}

static void auto_paths(const char *name, char *kv, char *man, size_t cap) {
    snprintf(kv, cap, "%s/%s.kv", KS.dir, name);
    snprintf(man, cap, "%s/%s.kv.json", KS.dir, name);
}

bool kvsnap_auto_load(engine *e, const char *name) {
    if (!kvsnap_auto_on() || !name[0]) return false;
    char kvpath[1200], manpath[1200];
    auto_paths(name, kvpath, manpath, sizeof kvpath);
    if (!exists(kvpath) || !exists(manpath)) return false;
    sbuf out = {0};
    kvsnap_err err = {0};
    bool ok = load_one(e, name, name, true, &out, &err);
    free(out.s);
    if (ok) return true;
    // what failed decides whether the file is at fault: bytes that are not
    // the ones its manifest names, or a manifest that does not recompute,
    // are removed so this request's cold prefill writes the snapshot again;
    // a budget with no room, or a key this server does not trust, leaves it
    bool damaged = err.code && (!strcmp(err.code, "snapshot_digest_mismatch") ||
                                !strcmp(err.code, "snapshot_record_invalid") ||
                                !strcmp(err.code, "snapshot_corrupt"));
    fprintf(stderr, "kv snapshot %s: not loaded (%s)%s\n", name, err.msg,
            damaged ? "; removed, it is written again after this prefill" : "");
    if (damaged) {
        pthread_mutex_lock(&KS.mu);
        auto_remove_pair(name);
        pthread_mutex_unlock(&KS.mu);
    }
    return false;
}

// The automatic shape: "pre-" and 32 lowercase hex digits, then `suffix`.
// Only such files are the cap's to remove, and the name is not one a caller
// may give a snapshot of their own.
static bool auto_shape(const char *s, const char *suffix) {
    if (strncmp(s, "pre-", 4)) return false;
    for (int i = 4; i < 36; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return false;
    return !strcmp(s + 36, suffix);
}

bool kvsnap_auto_shape(const char *name) { return name && auto_shape(name, ""); }

// Remove a preamble snapshot, manifest first: without its manifest a .kv is
// never loaded, so a failure between the two leaves nothing that is used,
// and a failure of the first leaves the pair whole. True when both are gone.
// Only regular files: a directory or a link of that name is left alone.
static bool auto_remove_pair(const char *name) {
    char kv[1200], man[1200];
    auto_paths(name, kv, man, sizeof kv);
    if (exists(man) && (!record_regular_file(man) || plat_remove(man) != 0)) return false;
    if (exists(kv) && (!record_regular_file(kv) || plat_remove(kv) != 0)) return false;
    return true;
}

// Bring the preamble snapshots under the cap, least recently written first,
// in one pass over the directory as it stood. `keep` is never removed. An
// entry that cannot be removed stays counted (it is on the disk) and the pass
// goes on to the next: the cap is then held by the ones that can go.
typedef struct { char name[44]; long long size, mtime; } auto_ent;

static int auto_ent_older(const void *a, const void *b) {
    const auto_ent *x = a, *y = b;
    if (x->mtime != y->mtime) return x->mtime < y->mtime ? -1 : 1;
    return strcmp(x->name, y->name);
}

static void auto_trim(const char *keep) {
    auto_ent *v = NULL;
    int n = 0, cap = 0;
    long long total = 0;
    plat_dir *d = plat_opendir(KS.dir);
    if (!d) return;
    const char *nm;
    while ((nm = plat_readdir(d))) {
        char path[1200];
        snprintf(path, sizeof path, "%s/%s", KS.dir, nm);
        // a manifest whose .kv is gone is half a pair: nothing can load it
        if (auto_shape(nm, ".kv.json")) {
            char kv[1200];
            snprintf(kv, sizeof kv, "%s/%.36s.kv", KS.dir, nm);
            if (!exists(kv)) plat_remove(path);
            continue;
        }
        if (!auto_shape(nm, ".kv")) continue;
        plat_stat_t st;
        if (plat_stat(path, &st) != 0) continue;
        total += (long long)st.st_size;
        if (!strncmp(nm, keep, 36) && keep[36] == 0) continue;
        if (n == cap) {
            int grown = cap ? cap * 2 : 64;
            auto_ent *g = realloc(v, sizeof(*v) * (size_t)grown);
            if (!g) break;   // out of memory: trim what is listed so far
            v = g; cap = grown;
        }
        snprintf(v[n].name, sizeof v[n].name, "%.36s", nm);
        v[n].size = (long long)st.st_size;
        v[n].mtime = (long long)st.st_mtime;
        n++;
    }
    plat_closedir(d);
    if (n > 1) qsort(v, (size_t)n, sizeof *v, auto_ent_older);
    int stuck = 0;
    for (int i = 0; i < n && total > KS.auto_cap; i++) {
        if (auto_remove_pair(v[i].name)) {
            total -= v[i].size;
            fprintf(stderr, "kv snapshot %s: removed, the preamble snapshots were over "
                    "their cap\n", v[i].name);
        } else if (stuck++ == 0) {
            fprintf(stderr, "kv snapshot %s: over the cap and cannot be removed; it stays "
                    "and counts against the cap\n", v[i].name);
        }
    }
    if (stuck > 1)
        fprintf(stderr, "kv snapshots: %d preamble snapshots over the cap cannot be removed\n", stuck);
    free(v);
}

void kvsnap_auto_save(engine *e, const char *name, int n) {
    if (!kvsnap_auto_on() || !name[0] || n < KS.auto_min) return;
    char kvpath[1200], manpath[1200];
    auto_paths(name, kvpath, manpath, sizeof kvpath);
    bool has_kv = exists(kvpath), has_man = exists(manpath);
    if (has_kv && has_man) return;
    if (has_kv || has_man) {
        // half a pair (a removal that failed between the two): nothing loads
        // it and the writer refuses beside it, so it goes first
        pthread_mutex_lock(&KS.mu);
        bool cleared = auto_remove_pair(name);
        pthread_mutex_unlock(&KS.mu);
        if (!cleared) {
            fprintf(stderr, "kv snapshot %s: not written (half of an earlier one is in "
                    "the way and cannot be removed)\n", name);
            return;
        }
    }
    jv *req = json_parse("{}", 2);
    sbuf out = {0};
    kvsnap_err err = {0};
    bool ok = req && save_one(e, name, n, req, &out, &err);
    jv_free(req);
    free(out.s);
    if (!ok) {
        fprintf(stderr, "kv snapshot %s: not written (%s)\n", name,
                err.msg[0] ? err.msg : "out of memory");
        return;
    }
    fprintf(stderr, "kv snapshot %s: written (%d tokens of preamble)\n", name, n);
    pthread_mutex_lock(&KS.mu);
    auto_trim(name);
    pthread_mutex_unlock(&KS.mu);
}

bool kvsnap_stage_manifest_file(const char *manpath, const char *body_open,
                                size_t body_len, const char *sign_key,
                                char *tmp_out, size_t tmp_cap) {
    if (!manpath || !*manpath || !body_open || body_len == 0 ||
        !tmp_out || tmp_cap == 0)
        return false;
    tmp_out[0] = 0;
    bool made = false;
    FILE *mf = plat_fopen_partial(manpath, "partial", tmp_out, tmp_cap, &made);
    if (!mf) return false;
    bool wrote = fwrite(body_open, 1, body_len, mf) == body_len;
    if (sign_key && sign_key[0]) {
        wrote = wrote && fputc('}', mf) != EOF;
        if (fclose(mf) != 0) wrote = false;
        wrote = wrote && record_sign(tmp_out, sign_key, NULL);
    } else {
        char chain[65];
        envelope_data_sha256(body_open, body_len, chain);
        wrote = wrote && fprintf(mf, ",\"chain\":{\"algo\":\"sha256\",\"prev\":\"\","
                                     "\"hash\":\"%s\"}}", chain) > 0;
        if (fclose(mf) != 0) wrote = false;
    }
    if (!wrote) {
        if (made) plat_remove(tmp_out);
        tmp_out[0] = 0;
        return false;
    }
    return true;
}

bool kvsnap_write_manifest_file(const char *manpath, const char *body_open,
                                size_t body_len, const char *sign_key) {
    char tmp[4200];
    if (!kvsnap_stage_manifest_file(manpath, body_open, body_len, sign_key,
                                    tmp, sizeof tmp))
        return false;
    if (!plat_replace_file(tmp, manpath)) {
        plat_remove(tmp);
        return false;
    }
    return true;
}

bool kvsnap_auto_origin(const engine *e, const char *name, char *out, size_t cap) {
    if (cap) out[0] = 0;
    if (!e || !name || !name[0] || strcmp(e->snap_name, name)) return false;
    snprintf(out, cap, "%s", e->snap_origin);
    return out[0] != 0;
}
