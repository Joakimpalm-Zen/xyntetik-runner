// Identity of the running server (R10.2.1). See provenance.h for what each
// field vouches for.
#include "provenance.h"
#include "build_arch.h"
#include "compat.h"
#include "envelope.h"
#include "model.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define PROV_OS "windows"
#elif defined(__APPLE__)
#define PROV_OS "macos"
#else
#define PROV_OS "linux"
#endif

typedef struct {
    uint64_t size, ino;
    int64_t  mtime, ctime;
} file_id;

// Everything below is guarded by mu. `gen` counts loads, so a digest that
// finishes after its model was swapped out is dropped instead of being filed
// under the model that replaced it.
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  hashed = PTHREAD_COND_INITIALIZER;   // hstate left H_HASHING
#ifndef RUNNER_BUILD_COMMIT
#define RUNNER_BUILD_COMMIT ""
#endif
#ifndef RUNNER_BUILD_DIRTY
#define RUNNER_BUILD_DIRTY 0
#endif
#define PROV_MAX_ADAPTERS 8
static char     binary_sha[65];
static bool     binary_ok;
static bool     resident;
static uint64_t gen;
static uint64_t load_gen;   // loads since start; never moved by an unload
static char    *model_path;
static int      n_adapters;
static char    *adapter_paths[PROV_MAX_ADAPTERS];
static float    adapter_scales[PROV_MAX_ADAPTERS];
static char     adapter_shas[PROV_MAX_ADAPTERS][65];
static bool     adapter_oks[PROV_MAX_ADAPTERS];
static char     sig_json[OMS_RESULT_JSON_CAP];      // oms_result_json, "" = no bundle
static char     asig_jsons[PROV_MAX_ADAPTERS][OMS_RESULT_JSON_CAP];
static int      env_state;
static char     env_detail[256];
static char     loaded_utc[32];
static file_id  load_id;
static bool     load_id_ok;
// H_PENDING: nothing has needed the digest yet, so no pass over the file has
// begun (see provenance_hash_at_load)
static enum { H_PENDING, H_HASHING, H_DONE, H_FAILED } hstate;
static char     model_sha[65];
static bool     hash_at_load;
static uint64_t pending_gen;     // the load an H_PENDING digest belongs to

// Digests this process has taken, by file identity: a reload or swap back to
// a file whose size, inode, mtime and ctime are unchanged is the same bytes,
// so its digest is reused instead of read again. Any rewrite moves ctime.
#define DIGEST_CACHE 8
static struct { file_id id; char sha[65]; bool used; } digest_cache[DIGEST_CACHE];
static int digest_cache_next;

static const char *cached_digest(const file_id *id);
static void cache_digest(const file_id *id, const char *sha);

static bool identify(const char *path, file_id *out) {
    return model_file_identity(path, NULL, &out->size, &out->ino,
                               &out->mtime, &out->ctime);
}

static bool same_file(const file_id *a, const file_id *b) {
    return a->size == b->size && a->ino == b->ino &&
           a->mtime == b->mtime && a->ctime == b->ctime;
}

static const char *cached_digest(const file_id *id) {
    for (int i = 0; i < DIGEST_CACHE; i++)
        if (digest_cache[i].used && same_file(&digest_cache[i].id, id))
            return digest_cache[i].sha;
    return NULL;
}

static void cache_digest(const file_id *id, const char *sha) {
    if (cached_digest(id)) return;
    digest_cache[digest_cache_next].id = *id;
    memcpy(digest_cache[digest_cache_next].sha, sha, 65);
    digest_cache[digest_cache_next].used = true;
    digest_cache_next = (digest_cache_next + 1) % DIGEST_CACHE;
}

void provenance_hash_at_load(bool on) {
    pthread_mutex_lock(&mu);
    hash_at_load = on;
    pthread_mutex_unlock(&mu);
}

void provenance_init(void) {
    char *exe = plat_executable_path();
    char sha[65];
    bool ok = exe && envelope_file_sha256(exe, sha);
    free(exe);
    pthread_mutex_lock(&mu);
    binary_ok = ok;
    if (ok) memcpy(binary_sha, sha, sizeof sha);
    pthread_mutex_unlock(&mu);
}

typedef struct {
    char    *path;
    uint64_t gen;
} hash_job;

// The digest is taken OUTSIDE the lock (it reads the whole file) and filed
// under it only if no other load has happened meanwhile. The file's identity
// is checked on both sides of the read: bytes that changed while being hashed
// produce a digest of no file that ever existed, so that digest is dropped.
static void *hash_model(void *arg) {
    hash_job *j = arg;
    file_id before, after;
    char sha[65];
    double t0 = plat_now();
    bool ok = identify(j->path, &before) &&
              envelope_file_sha256(j->path, sha) &&
              identify(j->path, &after) && same_file(&before, &after);
    if (ok) fprintf(stderr, "provenance: model sha256 taken (%.1f s)\n", plat_now() - t0);
    pthread_mutex_lock(&mu);
    if (ok) cache_digest(&before, sha);   // the bytes identified, whichever load
    if (resident && gen == j->gen) {
        // a file that was already replaced before the read began is caught by
        // the render-time check; here it only matters that the bytes hashed
        // are the bytes identified at load
        ok = ok && load_id_ok && same_file(&before, &load_id);
        hstate = ok ? H_DONE : H_FAILED;
        if (ok) memcpy(model_sha, sha, sizeof sha);
    }
    pthread_cond_broadcast(&hashed);
    pthread_mutex_unlock(&mu);
    free(j->path);
    free(j);
    return NULL;
}

// Begin the background digest of the resident model. Called with mu held,
// only while hstate is H_PENDING; leaves it H_HASHING, or H_FAILED when the
// thread could not be started.
static void start_hash_locked(void) {
    hstate = H_HASHING;
    hash_job *j = malloc(sizeof *j);
    char *jp = model_path ? strdup(model_path) : NULL;
    pthread_t th;
    pthread_attr_t at;
    bool started = false;
    if (j && jp && pthread_attr_init(&at) == 0) {
        j->path = jp;
        j->gen = pending_gen;
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        started = pthread_create(&th, &at, hash_model, j) == 0;
        pthread_attr_destroy(&at);
    }
    if (!started) {
        free(j);
        free(jp);
        hstate = H_FAILED;
        pthread_cond_broadcast(&hashed);
    }
}

void provenance_note_load(const provenance_load *l) {
    char *mp = strdup(l->model_path);
    const char *single_path = l->adapter_path;
    float single_scale = l->adapter_scale;
    const oms_result *single_sig = l->adapter_signature;
    int na = l->n_adapters;
    const char *const *in_paths = l->adapter_paths;
    const float *in_scales = l->adapter_scales;
    const oms_result *in_sigs = l->adapter_signatures;
    if (na <= 0 && single_path) {
        na = 1;
        in_paths = &single_path;
        in_scales = &single_scale;
        in_sigs = single_sig;
    }
    if (na < 0) na = 0;
    if (na > PROV_MAX_ADAPTERS) na = PROV_MAX_ADAPTERS;

    char *aps[PROV_MAX_ADAPTERS] = {0};
    char ashas[PROV_MAX_ADAPTERS][65];
    bool aoks[PROV_MAX_ADAPTERS] = {0};
    float ascales[PROV_MAX_ADAPTERS] = {0};
    // Adapters are small (megabytes); hash each here, so the record never
    // names an adapter in the stack without its digest and effective scale.
    for (int i = 0; i < na; i++) {
        memset(ashas[i], 0, sizeof ashas[i]);
        const char *p = (in_paths && in_paths[i]) ? in_paths[i] : NULL;
        aps[i] = p ? strdup(p) : NULL;
        aoks[i] = aps[i] && envelope_file_sha256(aps[i], ashas[i]);
        ascales[i] = in_scales ? in_scales[i] : 1.0f;
    }

    file_id id;
    bool id_ok = identify(l->model_path, &id);
    char utc[32] = "";
    time_t now = time(NULL);
    struct tm g;
#ifdef _WIN32
    gmtime_s(&g, &now);
#else
    gmtime_r(&now, &g);
#endif
    strftime(utc, sizeof utc, "%Y-%m-%dT%H:%M:%SZ", &g);

    pthread_mutex_lock(&mu);
    free(model_path);
    for (int i = 0; i < PROV_MAX_ADAPTERS; i++) {
        free(adapter_paths[i]);
        adapter_paths[i] = NULL;
        adapter_scales[i] = 0.0f;
        adapter_oks[i] = false;
        adapter_shas[i][0] = 0;
        asig_jsons[i][0] = 0;
    }
    model_path = mp;
    n_adapters = na;
    for (int i = 0; i < na; i++) {
        adapter_paths[i] = aps[i];
        adapter_scales[i] = ascales[i];
        adapter_oks[i] = aoks[i];
        memcpy(adapter_shas[i], ashas[i], sizeof ashas[i]);
        if (in_sigs && in_sigs[i].status[0])
            oms_result_json(&in_sigs[i], asig_jsons[i], sizeof asig_jsons[i]);
    }
    sig_json[0] = 0;
    if (l->signature && l->signature->status[0])
        oms_result_json(l->signature, sig_json, sizeof sig_json);
    env_state = l->envelope_state;
    snprintf(env_detail, sizeof env_detail, "%s",
             l->envelope_detail ? l->envelope_detail : "");
    memcpy(loaded_utc, utc, sizeof utc);
    load_id = id;
    load_id_ok = id_ok;
    model_sha[0] = 0;
    resident = mp != NULL;
    uint64_t my_gen = ++gen;
    load_gen++;
    // The same bytes hashed before (a reload, a swap back): their digest.
    // Otherwise the pass over the file starts now only when the server's
    // request path will need it (receipts, session images, KV snapshots);
    // anything else starts it on first need, so a load that sits idle reads
    // the file no further than the load did.
    const char *known = id_ok ? cached_digest(&id) : NULL;
    if (known) {
        memcpy(model_sha, known, 65);
        hstate = H_DONE;
    } else {
        hstate = H_PENDING;
        pending_gen = my_gen;
        if (hash_at_load) start_hash_locked();
    }
    pthread_mutex_unlock(&mu);
}

bool provenance_digests(char model[65], char binary[65]) {
    pthread_mutex_lock(&mu);
    uint64_t my_gen = gen;
    if (resident && hstate == H_PENDING) start_hash_locked();
    while (resident && gen == my_gen && hstate == H_HASHING)
        pthread_cond_wait(&hashed, &mu);
    file_id now;
    bool ok = resident && gen == my_gen && hstate == H_DONE && binary_ok &&
              load_id_ok && identify(model_path, &now) && same_file(&now, &load_id);
    if (ok) {
        memcpy(model, model_sha, 65);
        memcpy(binary, binary_sha, 65);
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

uint64_t provenance_load_generation(bool *is_resident) {
    pthread_mutex_lock(&mu);
    uint64_t g = load_gen;
    if (is_resident) *is_resident = resident;
    pthread_mutex_unlock(&mu);
    return g;
}

bool provenance_envelope_state(int *state) {
    pthread_mutex_lock(&mu);
    bool r = resident;
    if (r && state) *state = env_state;
    pthread_mutex_unlock(&mu);
    return r;
}

int provenance_expect(uint64_t want_generation, const char *want_sha256) {
    pthread_mutex_lock(&mu);
    int r = PROV_EXPECT_OK;
    if (!resident) {
        r = PROV_EXPECT_MISMATCH;
    } else if (want_generation && want_generation != load_gen) {
        r = PROV_EXPECT_MISMATCH;
    } else if (want_sha256 && *want_sha256) {
        // the digest on display is the one a client can have read: withheld
        // while it is being taken and once the file on disk has changed
        file_id now;
        bool changed = !load_id_ok || !identify(model_path, &now) ||
                       !same_file(&now, &load_id);
        // asked for the digest: take it, without waiting for it
        if (!changed && hstate == H_PENDING) start_hash_locked();
        if (changed || hstate != H_DONE) r = PROV_EXPECT_UNKNOWN;
        else if (strcmp(want_sha256, model_sha) != 0) r = PROV_EXPECT_MISMATCH;
    }
    pthread_mutex_unlock(&mu);
    return r;
}

void provenance_note_unload(void) {
    pthread_mutex_lock(&mu);
    resident = false;
    pthread_cond_broadcast(&hashed);
    gen++;   // an in-flight digest belongs to a model that is gone
    free(model_path);
    model_path = NULL;
    for (int i = 0; i < PROV_MAX_ADAPTERS; i++) {
        free(adapter_paths[i]);
        adapter_paths[i] = NULL;
        adapter_oks[i] = false;
        adapter_shas[i][0] = 0;
        asig_jsons[i][0] = 0;
    }
    n_adapters = 0;
    pthread_mutex_unlock(&mu);
}

static const char *envelope_state_name(int s) {
    switch (s) {
    case ENV_CERTIFIED:     return "certified";
    case ENV_OUTSIDE:       return "outside";
    case ENV_EXPERIMENTAL:  return "experimental";
    case ENV_INDETERMINATE: return "indeterminate";
    default:                return "unclassified";
    }
}

const char *provenance_build_commit(bool *dirty) {
    if (dirty) *dirty = RUNNER_BUILD_DIRTY != 0;
    return RUNNER_BUILD_COMMIT[0] ? RUNNER_BUILD_COMMIT : NULL;
}

void provenance_render(sbuf *b, const char *model_id) {
    pthread_mutex_lock(&mu);
    sb_lit(b, "\"build\":{\"binary_sha256\":");
    if (binary_ok) sb_str(b, binary_sha);
    else           sb_lit(b, "null");
    sb_lit(b, ",\"compiler\":");
    sb_str(b, __VERSION__);
    // the source it was built from (R6.67): git's HEAD at build time and
    // whether tracked files differed from it, stamped by the Makefile into
    // this object alone; null for a build that stamped none (no git tree, or
    // a build that does not go through that rule)
    sb_lit(b, ",\"commit\":");
    if (RUNNER_BUILD_COMMIT[0]) {
        sb_str(b, RUNNER_BUILD_COMMIT);
        sb_lit(b, RUNNER_BUILD_DIRTY ? ",\"dirty\":true" : ",\"dirty\":false");
    } else {
        sb_lit(b, "null,\"dirty\":null");
    }
    sb_lit(b, ",\"os\":\"" PROV_OS "\",\"arch\":\"" RUNNER_BUILD_ARCH "\"");
#ifdef RUNNER_T3_BUILD
    sb_lit(b, ",\"flavor\":\"t3\"");
#endif
    sb_lit(b, "},\"model\":");
    if (!resident) {
        sb_lit(b, "null,\"adapter\":null");
        pthread_mutex_unlock(&mu);
        return;
    }
    // Re-identify on every read: a file replaced after its digest was taken
    // must not keep that digest on display.
    file_id now;
    bool changed = !load_id_ok || !identify(model_path, &now) ||
                   !same_file(&now, &load_id);
    // the first read of the route is a need for the digest: take it now
    if (!changed && hstate == H_PENDING) start_hash_locked();
    const char *st = changed           ? "changed_since_load"
                   : hstate == H_DONE  ? "done"
                   : hstate == H_HASHING ? "hashing" : "unreadable";
    sb_lit(b, "{\"id\":");
    sb_str(b, model_id ? model_id : "");
    sb_lit(b, ",\"path\":");
    sb_str(b, model_path);
    sb_lit(b, ",\"sha256\":");
    if (!changed && hstate == H_DONE) sb_str(b, model_sha);
    else                              sb_lit(b, "null");
    sb_fmt(b, ",\"sha256_state\":\"%s\"", st);
    if (load_id_ok) sb_fmt(b, ",\"size\":%llu", (unsigned long long)load_id.size);
    else            sb_lit(b, ",\"size\":null");
    sb_fmt(b, ",\"loaded_utc\":\"%s\",\"load_generation\":%llu,\"signature\":",
           loaded_utc, (unsigned long long)load_gen);
    if (sig_json[0]) sb_put(b, sig_json, strlen(sig_json));
    else             sb_lit(b, "null");
    sb_fmt(b, ",\"envelope\":{\"state\":\"%s\",\"detail\":",
           envelope_state_name(env_state));
    sb_str(b, env_detail);
    sb_lit(b, "}},\"adapter\":");
    if (n_adapters <= 0) {
        sb_lit(b, "null");
    } else if (n_adapters == 1) {
        sb_lit(b, "{\"path\":");
        sb_str(b, adapter_paths[0] ? adapter_paths[0] : "");
        sb_lit(b, ",\"sha256\":");
        if (adapter_oks[0]) sb_str(b, adapter_shas[0]);
        else                sb_lit(b, "null");
        sb_fmt(b, ",\"scale\":%.9g,\"signature\":", (double)adapter_scales[0]);
        if (asig_jsons[0][0]) sb_put(b, asig_jsons[0], strlen(asig_jsons[0]));
        else                  sb_lit(b, "null");
        sb_lit(b, "}");
    } else {
        sb_lit(b, "[");
        for (int i = 0; i < n_adapters; i++) {
            if (i) sb_lit(b, ",");
            sb_lit(b, "{\"path\":");
            sb_str(b, adapter_paths[i] ? adapter_paths[i] : "");
            sb_lit(b, ",\"sha256\":");
            if (adapter_oks[i]) sb_str(b, adapter_shas[i]);
            else                sb_lit(b, "null");
            sb_fmt(b, ",\"scale\":%.9g,\"signature\":", (double)adapter_scales[i]);
            if (asig_jsons[i][0]) sb_put(b, asig_jsons[i], strlen(asig_jsons[i]));
            else                  sb_lit(b, "null");
            sb_lit(b, "}");
        }
        sb_lit(b, "]");
    }
    pthread_mutex_unlock(&mu);
}
