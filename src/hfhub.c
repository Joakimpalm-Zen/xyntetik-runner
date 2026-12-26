// `-hf owner/repo[:TAG]`: a GGUF from the Hugging Face Hub by repository id.
// See hfhub.h for the contract. The selection is pure and tested on its own;
// the transfer shells out to curl and is tested against a fake hub
// (tests/test_hf_fetch.py) through RUNNER_CURL.
#include "hfhub.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <string.h>
#include <sys/stat.h>

#include "compat.h"
#include "envelope.h"
#include "json.h"

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#define HF_SEP '\\'
#else
#include <sys/wait.h>
#include <unistd.h>
#define HF_SEP '/'
#endif

// ------------------------------------------------------------ selection

static const char *base_name(const char *name) {
    const char *b = strrchr(name, '/');
    return b ? b + 1 : name;
}

static bool ends_with_ci(const char *s, const char *suffix) {
    size_t n = strlen(s), m = strlen(suffix);
    if (m > n) return false;
    for (size_t i = 0; i < m; i++)
        if (tolower((unsigned char)s[n - m + i]) != tolower((unsigned char)suffix[i])) return false;
    return true;
}

static bool contains_ci(const char *s, const char *sub) {
    size_t m = strlen(sub);
    if (!m) return true;
    for (; *s; s++) {
        size_t i = 0;
        while (i < m && s[i] && tolower((unsigned char)s[i]) == tolower((unsigned char)sub[i])) i++;
        if (i == m) return true;
    }
    return false;
}

static bool is_mmproj_gguf(const char *name) {
    const char *base = base_name(name);
    return ends_with_ci(base, ".gguf") && contains_ci(base, "mmproj");
}

// `<prefix>-NNNNN-of-MMMMM.gguf`: *part (1-based) and *count when it matches
static bool part_suffix(const char *base, unsigned *part, unsigned *count, size_t *prefix_len) {
    size_t n = strlen(base);
    const char *tail = "-00000-of-00000.gguf";
    size_t m = strlen(tail);
    if (n < m + 1) return false;
    const char *p = base + n - m;
    if (p[0] != '-' || strncmp(p + 6, "-of-", 4) != 0 || !ends_with_ci(p + 15, ".gguf")) return false;
    for (int i = 1; i <= 5; i++) if (!isdigit((unsigned char)p[i])) return false;
    for (int i = 10; i <= 14; i++) if (!isdigit((unsigned char)p[i])) return false;
    *part = (unsigned)atoi(p + 1);
    *count = (unsigned)atoi(p + 10);
    *prefix_len = (size_t)(p - base);
    return *count > 0 && *part >= 1 && *part <= *count;
}

bool hf_is_first_part(const char *name, unsigned *count, size_t *prefix_len) {
    const char *base = base_name(name);
    unsigned part = 0, cnt = 0; size_t plen = 0;
    if (!part_suffix(base, &part, &cnt, &plen) || part != 1) return false;
    if (count) *count = cnt;
    if (prefix_len) *prefix_len = plen + (size_t)(base - name);
    return true;
}

// a candidate: a .gguf that is not a vision projector, and for a multipart
// file only its first part
static bool is_candidate(const char *name) {
    const char *base = base_name(name);
    if (!ends_with_ci(base, ".gguf")) return false;
    if (is_mmproj_gguf(base)) return false;
    unsigned part = 0, cnt = 0; size_t plen = 0;
    if (part_suffix(base, &part, &cnt, &plen)) return part == 1;
    return true;
}

// the base name without ".gguf" and without a part suffix, into out
static void stem_of(const char *name, char *out, size_t cap) {
    const char *base = base_name(name);
    size_t n = strlen(base);
    unsigned part = 0, cnt = 0; size_t plen = 0;
    if (part_suffix(base, &part, &cnt, &plen)) n = plen;
    else if (ends_with_ci(base, ".gguf")) n -= 5;
    if (n >= cap) n = cap - 1;
    memcpy(out, base, n);
    out[n] = 0;
}

static bool token_boundary(char c) {
    return c == 0 || c == '-' || c == '_' || c == '.';
}

// `tag` as a whole token of `stem`, case-insensitive
static bool tag_matches(const char *stem, const char *tag) {
    size_t m = strlen(tag);
    if (!m) return true;
    for (const char *p = stem; *p; p++) {
        if (p != stem && !token_boundary(p[-1])) continue;
        size_t i = 0;
        while (i < m && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)tag[i])) i++;
        if (i == m && token_boundary(p[m])) return true;
    }
    return false;
}

static void list_candidates(const char *const *names, int n, char *err, size_t cap, size_t at) {
    int listed = 0;
    for (int i = 0; i < n && at < cap; i++) {
        if (!is_candidate(names[i])) continue;
        if (listed == 8) { at += (size_t)snprintf(err + at, cap - at, ", ..."); break; }
        at += (size_t)snprintf(err + at, cap - at, "%s%s", listed ? ", " : "", base_name(names[i]));
        listed++;
    }
}

int hf_select_file(const char *const *names, int n, const char *tag, char *err, size_t errcap) {
    int found = -1, count = 0, total = 0;
    char stem[512];
    for (int i = 0; i < n; i++) {
        if (!is_candidate(names[i])) continue;
        total++;
        if (tag && *tag) {
            stem_of(names[i], stem, sizeof stem);
            if (!tag_matches(stem, tag)) continue;
        }
        if (found < 0) found = i;
        count++;
    }
    if (total == 0) {
        snprintf(err, errcap, "no GGUF file in the repository");
        return -1;
    }
    if (count == 1) return found;
    if (count == 0) {
        size_t at = (size_t)snprintf(err, errcap, "no GGUF file matches tag %s; the repository has: ", tag);
        list_candidates(names, n, err, errcap, at < errcap ? at : errcap - 1);
        return -1;
    }
    size_t at = (size_t)snprintf(err, errcap, "%d GGUF files %s; choose one with -hf REPO:TAG, from: ",
                                 count, tag && *tag ? "match the tag" : "in the repository");
    list_candidates(names, n, err, errcap, at < errcap ? at : errcap - 1);
    return -1;
}

// -------------------------------------------------------------- transfer

// A lookup that found nothing to fetch takes back the directory it made for
// the repository, and the file list in it; one that existed before stays.
static void forget_lookup(bool made, const char *list, const char *dir) {
    if (!made) return;
    plat_remove(list);
    plat_rmdir(dir);
}

// mkdir -p over `path`'s directories (the last component included)
static bool mkdir_p(const char *path) {
    char buf[2048];
    size_t n = strlen(path);
    if (n >= sizeof buf) return false;
    memcpy(buf, path, n + 1);
    for (size_t i = 1; i < n; i++) {
        if (buf[i] != '/' && buf[i] != '\\') continue;
        char c = buf[i]; buf[i] = 0;
#ifdef _WIN32
        bool drive_root = i == 2 && buf[1] == ':';
#else
        bool drive_root = false;
#endif
        if (!drive_root && !plat_mkdir_exist_ok(buf)) return false;
        buf[i] = c;
    }
    return plat_mkdir_exist_ok(buf);
}

static bool file_size(const char *path, long long *size) {
    // 64-bit on Windows too: MinGW's stat() keeps st_size in 32 bits and
    // fails with EOVERFLOW past 2 GiB, which every real checkpoint is
    // (compat.h's plat_stat_t)
    plat_stat_t st;
    if (plat_stat(path, &st) != 0) return false;
    *size = (long long)st.st_size;
    return true;
}

static const char *curl_program(void) {
    const char *c = getenv("RUNNER_CURL");
    return c && *c ? c : "curl";
}

// curl -L --fail [-sS] [-K -] -o out url ; 0 on success
//
// HF_TOKEN reaches curl as a config line on its standard input (`-K -`), never
// as an argument: a program's arguments are in the process list, where every
// user of the machine reads them for as long as a download runs (it was
// `-H "Authorization: Bearer <token>"` until R6.68.65).
static int curl_get(const char *url, const char *out, bool quiet, char *err, size_t errcap) {
    char cfg[PLAT_SPAWN_STDIN_MAX];
    size_t cn = 0;
    const char *token = getenv("HF_TOKEN");
    bool auth = token && *token;
    if (auth) {
        // header = "Authorization: Bearer <token>", the token escaped as a
        // curl config string; a token that cannot be a header value is refused
        cn = (size_t)snprintf(cfg, sizeof cfg, "header = \"Authorization: Bearer ");
        for (const char *p = token; *p; p++) {
            unsigned char c = (unsigned char)*p;
            if (c < 0x20 || c == 0x7f || cn + 4 >= sizeof cfg) {
                snprintf(err, errcap, "HF_TOKEN is not a token (a control character, or too long)");
                return -1;
            }
            if (c == '"' || c == '\\') cfg[cn++] = '\\';
            cfg[cn++] = (char)c;
        }
        cfg[cn++] = '"';
        cfg[cn++] = '\n';
    }
    const char *argv[16];
    int n = 0;
    argv[n++] = curl_program();
    argv[n++] = "-L"; argv[n++] = "--fail"; argv[n++] = "--retry"; argv[n++] = "3";
    if (quiet) argv[n++] = "-sS";
    if (auth) { argv[n++] = "-K"; argv[n++] = "-"; }
    argv[n++] = "-o"; argv[n++] = out;
    argv[n++] = url;
    argv[n] = NULL;
    int rc = plat_spawn_wait_stdin(argv, auth ? cfg : NULL, cn);
    memset(cfg, 0, sizeof cfg);
    if (rc == -1) snprintf(err, errcap, "cannot run %s (set RUNNER_CURL, or install curl)", curl_program());
    else if (rc != 0) snprintf(err, errcap, "%s exited %d fetching %s", curl_program(), rc, url);
    return rc;
}

static bool cache_root(char *out, size_t cap) {
    const char *c = getenv("RUNNER_HF_CACHE");
    if (c && *c) return snprintf(out, cap, "%s", c) < (int)cap;
#ifdef _WIN32
    const char *base = getenv("LOCALAPPDATA");
    if (!base || !*base) return false;
    return snprintf(out, cap, "%s\\xyntetik-runner\\hf", base) < (int)cap;
#else
    const char *base = getenv("HOME");
    if (!base || !*base) return false;
    return snprintf(out, cap, "%s/.cache/xyntetik-runner/hf", base) < (int)cap;
#endif
}

// a repo file name as a cache-relative path: '/' becomes the platform's separator
// A repository file name the cache may hold. The listing is the Hub's, and
// a repository's owner writes it, so a name is DATA: one with a `..` segment,
// an absolute path, a drive letter, a backslash or a control character used
// to become a cache path under it and be written wherever it pointed (sweep,
// 2026-09-27). Refused whole, never repaired: a listing that carries one is
// not one to fetch from.
static bool safe_rfilename(const char *rf) {
    if (!rf || !*rf || *rf == '/' || *rf == '\\') return false;
    const char *seg = rf;
    for (const char *p = rf;; p++) {
        unsigned char c = (unsigned char)*p;
        if (c && (c < 0x20 || c == 0x7f || c == '\\' || c == ':')) return false;
        if (c == '/' || c == 0) {
            size_t n = (size_t)(p - seg);
            if (n == 0) return false;                       // "a//b" or a trailing "/"
            if (n == 1 && seg[0] == '.') return false;
            if (n == 2 && seg[0] == '.' && seg[1] == '.') return false;
            if (c == 0) return true;
            seg = p + 1;
        }
    }
}

// One segment of a repository id ("owner" or "repo"): what the Hub itself
// allows in a name, letters, digits, '-', '_' and '.', and not "." or "..".
// The id goes into the API URL and, with '/' turned into "--", names the
// cache directory, so anything else (a space, '?', '#', '%', a backslash, a
// ':' that is an NTFS stream separator on Windows) reached the request line or
// the filesystem as typed.
static bool safe_repo_segment(const char *s, size_t n) {
    if (n == 0 || (n == 1 && s[0] == '.') || (n == 2 && s[0] == '.' && s[1] == '.')) return false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '-' && c != '_' && c != '.') return false;
    }
    return true;
}

static void local_name(const char *rfilename, char *out, size_t cap) {
    size_t n = strlen(rfilename);
    if (n >= cap) n = cap - 1;
    for (size_t i = 0; i < n; i++) out[i] = rfilename[i] == '/' ? HF_SEP : rfilename[i];
    out[n] = 0;
}

// The transfer URL of one repository file. A file name is not a URL: curl
// refuses one with a space outright (exit 3), and '#' or '?' cut the path
// short, so every byte outside RFC 3986's unreserved set is percent-encoded;
// '/' stays the folder separator (R6.68.66). The repository id needs none
// (safe_repo_segment). False when the URL does not fit.
static bool resolve_url(char *out, size_t cap, const char *repo, const char *rfilename) {
    static const char hexd[] = "0123456789ABCDEF";
    int at = snprintf(out, cap, "https://huggingface.co/%s/resolve/main/", repo);
    if (at < 0 || (size_t)at >= cap) return false;
    size_t n = (size_t)at;
    for (const unsigned char *p = (const unsigned char *)rfilename; *p; p++) {
        // ASCII by range, not isalnum: a locale may call a high byte a letter
        bool plain = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                     (*p >= '0' && *p <= '9') || *p == '-' || *p == '.' || *p == '_' ||
                     *p == '~' || *p == '/';
        if (n + (plain ? 1 : 3) >= cap) return false;
        if (plain) { out[n++] = (char)*p; continue; }
        out[n++] = '%';
        out[n++] = hexd[*p >> 4];
        out[n++] = hexd[*p & 15];
    }
    out[n] = 0;
    return true;
}

// the local digest for a caller that reports it (hex_out non-NULL): the LFS
// check has computed it already; a file verified by its size alone is hashed
static bool digest_out(const char *target, bool have_hex, const char hex[65], char *hex_out,
                       char *err, size_t errcap) {
    if (!hex_out) return true;
    if (have_hex) { memcpy(hex_out, hex, 65); return true; }
    if (envelope_file_sha256(target, hex_out)) return true;
    snprintf(err, errcap, "cannot read %s to compute its sha256", target);
    return false;
}

// one file of the repository: exists in the cache and verifies, or is fetched
// into `<target>.part`, verified, and renamed. `quiet` silences curl's
// progress meter (stderr is not a terminal); the one-line hf: notes stay,
// they are the record of what was loaded from where. `hex_out` (65 bytes,
// may be NULL) receives the local file's SHA-256.
static bool ensure_file(const char *repo, const char *rfilename, const char *repodir,
                        long long size, const char *sha, bool quiet, char *hex_out,
                        char *err, size_t errcap) {
    char rel[1024], target[2048], part[2100], url[4096];
    local_name(rfilename, rel, sizeof rel);
    if (snprintf(target, sizeof target, "%s%c%s", repodir, HF_SEP, rel) >= (int)sizeof target) {
        snprintf(err, errcap, "cache path too long for %s", rfilename);
        return false;
    }
    // the parent directories of a nested file
    char parent[2048];
    memcpy(parent, target, strlen(target) + 1);
    char *slash = strrchr(parent, HF_SEP);
    if (slash) { *slash = 0; if (!mkdir_p(parent)) { snprintf(err, errcap, "cannot create %s", parent); return false; } }

    char hex[65];
    long long have = 0;
    if (file_size(target, &have)) {
        bool ok = sha && *sha ? (envelope_file_sha256(target, hex) && strcmp(hex, sha) == 0)
                              : (size < 0 || have == size);
        if (ok) {
            fprintf(stderr, "hf: %s/%s cached\n", repo, rfilename);
            return digest_out(target, sha && *sha, hex, hex_out, err, errcap);
        }
        fprintf(stderr, "hf: %s/%s in the cache does not verify, fetching again\n", repo, rfilename);
        plat_remove(target);
    }
    snprintf(part, sizeof part, "%s.part", target);
    plat_remove(part);
    if (!resolve_url(url, sizeof url, repo, rfilename)) {
        snprintf(err, errcap, "transfer URL too long for %s", rfilename);
        return false;
    }
    fprintf(stderr, "hf: fetching %s/%s\n", repo, rfilename);
    if (curl_get(url, part, quiet, err, errcap) != 0) { plat_remove(part); return false; }
    if (sha && *sha) {
        if (!envelope_file_sha256(part, hex) || strcmp(hex, sha) != 0) {
            plat_remove(part);
            snprintf(err, errcap, "%s/%s: sha256 of the download does not match the Hub's LFS record "
                                  "(%.16s... expected %.16s...)", repo, rfilename, hex, sha);
            return false;
        }
    } else if (size >= 0 && (!file_size(part, &have) || have != size)) {
        plat_remove(part);
        snprintf(err, errcap, "%s/%s: downloaded %lld bytes, the Hub lists %lld", repo, rfilename, have, size);
        return false;
    }
    if (plat_rename(part, target) != 0) {
        plat_remove(part);
        snprintf(err, errcap, "cannot move %s into place: %s", part, strerror(errno));
        return false;
    }
    return digest_out(target, sha && *sha, hex, hex_out, err, errcap);
}

static char *abs_path(const char *p) {
    char buf[4096];
    return strdup(plat_realpath(p, buf, sizeof buf) ? buf : p);
}

// one verified file into the report
static bool report_file(hf_files *out, const char *repodir, const char *rfilename,
                        const char hex[65], const char *how, char *err, size_t errcap) {
    char rel[1024], target[2048];
    local_name(rfilename, rel, sizeof rel);
    if (snprintf(target, sizeof target, "%s%c%s", repodir, HF_SEP, rel) >= (int)sizeof target) {
        snprintf(err, errcap, "cache path too long for %s", rfilename);
        return false;
    }
    long long size = 0;
    hf_file *grown = realloc(out->files, (size_t)(out->n + 1) * sizeof *grown);
    if (!grown || !file_size(target, &size)) {
        if (grown) out->files = grown;
        snprintf(err, errcap, "cannot report %s", target);
        return false;
    }
    out->files = grown;
    hf_file *f = &out->files[out->n];
    if (!(f->path = abs_path(target))) { snprintf(err, errcap, "out of memory"); return false; }
    f->size = size;
    memcpy(f->sha256, hex, 65);
    f->verification = how;
    out->n++;
    out->total += size;
    return true;
}

void hf_files_free(hf_files *f) {
    if (!f) return;
    for (int i = 0; i < f->n; i++) free(f->files[i].path);
    free(f->files);
    memset(f, 0, sizeof *f);
}

// The last file fetch_impl handed out and where it came from, for
// hf_source_for: "hf:<owner>/<repo>@<revision>".
static char g_src_path[2048], g_src[640];

const char *hf_source_for(const char *path) {
    return path && g_src[0] && !strcmp(path, g_src_path) ? g_src : NULL;
}

// hf_fetch and hf_fetch_files: `flag` names the option in messages, `strict`
// refuses a file the Hub lists with neither a digest nor a size, `out` (may
// be NULL) receives the report
static char *fetch_impl(const char *spec, const char *flag, bool strict, hf_files *out,
                        char *err, size_t errcap) {
    err[0] = 0;
    // owner/repo[:TAG]; a tag is what follows the last ':' after the slash
    const char *slash = strchr(spec, '/');
    if (!slash || slash == spec || !slash[1] || strchr(slash + 1, '/')) {
        snprintf(err, errcap, "%s wants owner/repo[:TAG], got %s", flag, spec);
        return NULL;
    }
    const char *colon = strrchr(slash, ':');
    char repo[512], tag[128] = "";
    size_t rn = colon ? (size_t)(colon - spec) : strlen(spec);
    if (rn >= sizeof repo || (colon && strlen(colon + 1) >= sizeof tag)) {
        snprintf(err, errcap, "%s spec too long", flag);
        return NULL;
    }
    memcpy(repo, spec, rn); repo[rn] = 0;
    size_t on = (size_t)(slash - spec);
    if (!safe_repo_segment(repo, on) || !safe_repo_segment(repo + on + 1, rn - on - 1)) {
        snprintf(err, errcap, "%s wants owner/repo[:TAG], got %s", flag, spec);
        return NULL;
    }
    if (colon) memcpy(tag, colon + 1, strlen(colon + 1) + 1);
    if (colon && !tag[0]) { snprintf(err, errcap, "%s %s: empty tag after ':'", flag, spec); return NULL; }

    char root[1024], repodir[1600];
    if (!cache_root(root, sizeof root)) {
        snprintf(err, errcap, "no cache directory: set RUNNER_HF_CACHE");
        return NULL;
    }
    // owner--repo, one directory per repository
    // every '/' becomes "--", so the flat name can be longer than the spec;
    // a spec that would not fit is refused here rather than overflowing
    // (511 characters of "a/bbb..." did, under ASan, 2026-09-22)
    char flat[512];
    size_t fl = 0;
    for (size_t i = 0; i < rn; i++) {
        size_t need = repo[i] == '/' ? 2 : 1;
        if (fl + need >= sizeof flat) {
            snprintf(err, errcap, "%s %s: repository name too long", flag, spec);
            return NULL;
        }
        if (repo[i] == '/') { flat[fl++] = '-'; flat[fl++] = '-'; }
        else flat[fl++] = repo[i];
    }
    flat[fl] = 0;
    snprintf(repodir, sizeof repodir, "%s%c%s", root, HF_SEP, flat);
    // a lookup that fails leaves no trace: the directory goes again if this
    // run made it (an existing one, with files from earlier runs, stays)
    plat_stat_t rst;
    bool made = plat_stat(repodir, &rst) != 0;
    if (!mkdir_p(repodir)) {
        snprintf(err, errcap, "cannot create cache directory %s: %s", repodir, strerror(errno));
        return NULL;
    }

    bool quiet = !plat_is_terminal(2);   // a console, not NUL or a pipe
    // the file list, with blob sizes and LFS hashes, fetched fresh every time
    // so a tag added to the repository since the last run is seen
    char api_url[1024], api_path[1700];
    snprintf(api_url, sizeof api_url, "https://huggingface.co/api/models/%s?blobs=true", repo);
    snprintf(api_path, sizeof api_path, "%s%c.files.json", repodir, HF_SEP);
    if (curl_get(api_url, api_path, true, err, errcap) != 0) {
        size_t at = strlen(err);
        if (at < errcap)
            snprintf(err + at, errcap - at, " (does %.200s exist? a gated or private repository needs HF_TOKEN)", repo);
        forget_lookup(made, api_path, repodir);
        return NULL;
    }
    size_t jn = 0;
    char *js = plat_read_file(api_path, 0, &jn);
    jv *doc = js ? json_parse(js, jn) : NULL;
    free(js);
    jv *sib = doc ? jv_get(doc, "siblings") : NULL;
    if (!sib || sib->type != J_ARR) {
        jv_free(doc);
        snprintf(err, errcap, "unexpected file list from the Hub for %s", repo);
        forget_lookup(made, api_path, repodir);
        return NULL;
    }
    const char **names = calloc((size_t)(sib->n ? sib->n : 1), sizeof *names);
    if (!names) { jv_free(doc); snprintf(err, errcap, "out of memory"); return NULL; }
    int n = 0;
    for (int i = 0; i < sib->n; i++) {
        const char *rf = jv_str(jv_get(sib->items[i], "rfilename"), NULL);
        if (!rf) continue;
        if (!safe_rfilename(rf)) {
            snprintf(err, errcap, "%s lists a file name the cache will not hold (%.120s); "
                                  "refusing the repository", repo, rf);
            free(names); jv_free(doc);
            forget_lookup(made, api_path, repodir);
            return NULL;
        }
        names[n++] = rf;
    }
    int pick = hf_select_file(names, n, tag, err, errcap);
    if (pick < 0) {
        // the selection names -hf in its advice; another flag gets its own name
        char *at = strcmp(flag, "-hf") ? strstr(err, "-hf REPO:TAG") : NULL;
        if (at) {
            char tail[1024];
            snprintf(tail, sizeof tail, "%s", at + 3);
            snprintf(at, errcap - (size_t)(at - err), "%s%s", flag, tail);
        }
        free(names); jv_free(doc);
        forget_lookup(made, api_path, repodir);
        return NULL;
    }

    // every part of the chosen file, first part first
    const char *first = names[pick];
    unsigned parts = 1; size_t plen = 0;
    bool multipart = hf_is_first_part(first, &parts, &plen);
    bool ok = true;
    for (unsigned k = 1; ok && k <= parts; k++) {
        char want[1024];
        if (multipart) snprintf(want, sizeof want, "%.*s-%05u-of-%05u.gguf", (int)plen, first, k, parts);
        else snprintf(want, sizeof want, "%s", first);
        jv *entry = NULL;
        for (int i = 0; i < sib->n; i++)
            if (!strcmp(jv_str(jv_get(sib->items[i], "rfilename"), ""), want)) { entry = sib->items[i]; break; }
        if (!entry) { snprintf(err, errcap, "%s lists no part %u of %s", repo, k, first); ok = false; break; }
        jv *lfs = jv_get(entry, "lfs");
        const char *sha = lfs ? jv_str(jv_get(lfs, "sha256"), NULL) : NULL;
        // The size is what verifies a file with no LFS record, and like the
        // name it is the repository owner's data. It was cast straight to
        // long long: 1e300 is undefined there (x86 made it negative, which
        // read as "unknown" and skipped the check; arm64 saturated). Absent
        // stays unknown; anything present must be a whole, non-negative byte
        // count a file can have, or the repository is refused.
        jv *szv = jv_get(entry, "size");
        long long size = -1;
        if (szv) {
            double sz = szv->type == J_NUM ? szv->num : -1;
            if (!(sz >= 0 && sz <= 9007199254740992.0) || sz != floor(sz)) {
                snprintf(err, errcap, "%s lists an impossible size for %s; "
                                      "refusing the repository", repo, want);
                ok = false;
                break;
            }
            size = (long long)sz;
        }
        if (strict && !(sha && *sha) && size < 0) {
            snprintf(err, errcap, "%s lists neither a sha256 nor a size for %s; %s reports "
                                  "only transfers it could verify", repo, want, flag);
            ok = false;
            break;
        }
        char hex[65];
        ok = ensure_file(repo, want, repodir, size, sha, quiet, out ? hex : NULL, err, errcap) &&
             (!out || report_file(out, repodir, want, hex, sha && *sha ? "hub_sha256" : "hub_size",
                                  err, errcap));
    }
    char *result = NULL;
    if (ok) {
        char rel[1024], target[2048];
        local_name(first, rel, sizeof rel);
        if (snprintf(target, sizeof target, "%s%c%s", repodir, HF_SEP, rel) >= (int)sizeof target)
            snprintf(err, errcap, "cache path too long for %s", first);
        else if (!(result = strdup(target)))
            snprintf(err, errcap, "out of memory");
        if (result) {
            // the commit the listing describes (the files were checked against
            // its LFS digests), else the ref the download names
            const char *rev = jv_str(jv_get(doc, "sha"), "");
            bool commit = strlen(rev) == 40;
            for (size_t i = 0; commit && i < 40; i++) commit = isxdigit((unsigned char)rev[i]);
            snprintf(g_src_path, sizeof g_src_path, "%s", result);
            snprintf(g_src, sizeof g_src, "hf:%s@%s", repo, commit ? rev : "main");
        }
    }
    free(names);
    jv_free(doc);
    return result;
}

char *hf_fetch(const char *spec, char *err, size_t errcap) {
    return fetch_impl(spec, "-hf", false, NULL, err, errcap);
}

char *hf_fetch_mmproj(const char *spec, int *out_matches, char *err, size_t errcap) {
    if (out_matches) *out_matches = 0;
    if (err && errcap) err[0] = 0;
    if (!spec || !*spec) return NULL;
    const char *slash = strchr(spec, '/');
    if (!slash || slash == spec || !slash[1] || strchr(slash + 1, '/')) return NULL;
    const char *colon = strrchr(slash, ':');
    char repo[512];
    size_t rn = colon ? (size_t)(colon - spec) : strlen(spec);
    if (rn >= sizeof repo) return NULL;
    memcpy(repo, spec, rn);
    repo[rn] = 0;
    size_t on = (size_t)(slash - spec);
    if (!safe_repo_segment(repo, on) || !safe_repo_segment(repo + on + 1, rn - on - 1))
        return NULL;

    char root[1024], repodir[1600], flat[512];
    if (!cache_root(root, sizeof root)) return NULL;
    size_t fl = 0;
    for (size_t i = 0; i < rn; i++) {
        size_t need = repo[i] == '/' ? 2 : 1;
        if (fl + need >= sizeof flat) return NULL;
        if (repo[i] == '/') { flat[fl++] = '-'; flat[fl++] = '-'; }
        else flat[fl++] = repo[i];
    }
    flat[fl] = 0;
    snprintf(repodir, sizeof repodir, "%s%c%s", root, HF_SEP, flat);

    char api_path[1700];
    snprintf(api_path, sizeof api_path, "%s%c.files.json", repodir, HF_SEP);
    size_t jn = 0;
    char *js = plat_read_file(api_path, 0, &jn);
    if (!js) return NULL;
    jv *doc = json_parse(js, jn);
    free(js);
    jv *sib = doc ? jv_get(doc, "siblings") : NULL;
    if (!sib || sib->type != J_ARR) { jv_free(doc); return NULL; }

    jv *match_entry = NULL;
    const char *match_rf = NULL;
    int matches = 0;
    for (int i = 0; i < sib->n; i++) {
        const char *rf = jv_str(jv_get(sib->items[i], "rfilename"), NULL);
        if (!rf || !safe_rfilename(rf) || !is_mmproj_gguf(rf)) continue;
        unsigned part = 0, cnt = 0; size_t plen = 0;
        if (part_suffix(base_name(rf), &part, &cnt, &plen) && part != 1) continue;
        matches++;
        match_entry = sib->items[i];
        match_rf = rf;
    }
    if (out_matches) *out_matches = matches;
    if (matches != 1 || !match_entry || !match_rf) {
        jv_free(doc);
        return NULL;
    }

    jv *lfs = jv_get(match_entry, "lfs");
    const char *sha = lfs ? jv_str(jv_get(lfs, "sha256"), NULL) : NULL;
    jv *szv = jv_get(match_entry, "size");
    long long size = -1;
    if (szv) {
        double sz = szv->type == J_NUM ? szv->num : -1;
        if (!(sz >= 0 && sz <= 9007199254740992.0) || sz != floor(sz)) {
            snprintf(err, errcap, "%s lists an impossible size for %s", repo, match_rf);
            jv_free(doc);
            return NULL;
        }
        size = (long long)sz;
    }
    bool quiet = !plat_is_terminal(2);
    if (!ensure_file(repo, match_rf, repodir, size, sha, quiet, NULL, err, errcap)) {
        jv_free(doc);
        return NULL;
    }
    char rel[1024], target[2048];
    local_name(match_rf, rel, sizeof rel);
    char *result = NULL;
    if (snprintf(target, sizeof target, "%s%c%s", repodir, HF_SEP, rel) < (int)sizeof target)
        result = strdup(target);
    jv_free(doc);
    return result;
}

bool hf_fetch_files(const char *spec, const char *flag, hf_files *out, char *err, size_t errcap) {
    memset(out, 0, sizeof *out);
    char *first = fetch_impl(spec, flag, true, out, err, errcap);
    if (!first) { hf_files_free(out); return false; }
    free(first);
    return true;
}

// ------------------------------------------------------ offline inventory

void hf_cache_free(hf_cache *c) {
    if (!c) return;
    for (int i = 0; i < c->n; i++) {
        hf_cached_model *m = &c->models[i];
        for (int j = 0; j < m->n; j++) {
            free(m->files[j].path);
            free(m->files[j].name);
        }
        free(m->files); free(m->path); free(m->cache_dir); free(m->repo);
    }
    for (int i = 0; i < c->n_errors; i++) {
        free(c->errors[i].path); free(c->errors[i].message);
    }
    free(c->root); free(c->models); free(c->errors);
    memset(c, 0, sizeof *c);
}

static char *cache_join(const char *a, const char *b) {
    size_t n = strlen(a), k = strlen(b);
    char *p = malloc(n + k + 2);
    if (p) { memcpy(p, a, n); p[n] = HF_SEP; memcpy(p + n + 1, b, k + 1); }
    return p;
}

static bool cache_error(hf_cache *c, const char *path, const char *message) {
    hf_cache_error e = {strdup(path), strdup(message)};
    hf_cache_error *p = realloc(c->errors, sizeof *p * (size_t)(c->n_errors + 1));
    if (p) c->errors = p;
    if (!p || !e.path || !e.message) { free(e.path); free(e.message); return false; }
    c->errors[c->n_errors++] = e;
    return true;
}

static bool cache_add(hf_cache *c, const char *dir, const char *repo,
                      const char *name, const char *path, bool sizes_only,
                      jv *listing, const plat_stat_t *before) {
    hf_cached_model *p = realloc(c->models, sizeof *p * (size_t)(c->n + 1));
    if (!p) return false;
    c->models = p;
    hf_cached_model *m = &c->models[c->n++];
    memset(m, 0, sizeof *m);
    m->path = strdup(path); m->cache_dir = strdup(dir);
    m->repo = repo ? strdup(repo) : NULL;
    m->files = calloc(1, sizeof *m->files);
    m->parts = 1; m->complete = true;
    m->auxiliary = is_mmproj_gguf(name);
    if (!m->path || !m->cache_dir || (repo && !m->repo) || !m->files) return false;
    m->n = 1;
    hf_cached_file *f = m->files;
    f->path = strdup(path); f->name = strdup(name);
    f->size = (long long)before->st_size; m->size = f->size;
    f->listed_size = -1; f->listing_match = -1;
    f->hash_status = sizes_only ? "not_requested" : "computed";
    if (!f->path || !f->name) return false;
    if (!sizes_only) {
        fprintf(stderr, "cached: hashing %s (%lld bytes)\n", path, f->size);
        bool ok = envelope_file_sha256(path, f->sha256);
        plat_stat_t after;
        bool link = false;
        bool stable = plat_stat_nofollow(path, &after, &link) == 0 && !link &&
            before->st_size == after.st_size && before->st_mtime == after.st_mtime &&
            before->st_ctime == after.st_ctime && before->st_ino == after.st_ino &&
            before->st_dev == after.st_dev;
#ifndef _WIN32
#ifdef __APPLE__
        stable = stable && before->st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec &&
                           before->st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec;
#else
        stable = stable && before->st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
                           before->st_ctim.tv_nsec == after.st_ctim.tv_nsec;
#endif
#endif
        if (!ok || !stable) {
            f->sha256[0] = 0;
            f->hash_status = ok ? "changed" : "unreadable";
            if (!cache_error(c, path, ok ? "file changed while hashing" : "cannot hash file")) return false;
        }
    }
    jv *siblings = jv_get(listing, "siblings");
    for (int i = 0; siblings && siblings->type == J_ARR && i < siblings->n; i++) {
        jv *e = siblings->items[i];
        if (strcmp(jv_str(jv_get(e, "rfilename"), ""), name)) continue;
        const char *sha = jv_str(jv_get(jv_get(e, "lfs"), "sha256"), "");
        bool valid = strlen(sha) == 64;
        for (int k = 0; valid && k < 64; k++) valid = isxdigit((unsigned char)sha[k]);
        if (valid) {
            for (int k = 0; k < 64; k++) f->listed_sha256[k] = (char)tolower((unsigned char)sha[k]);
            if (*f->sha256) f->listing_match = strcmp(f->sha256, f->listed_sha256) == 0;
        }
        jv *sz = jv_get(e, "size");
        if (sz && sz->type == J_NUM && sz->num >= 0 && sz->num <= 9007199254740992.0 && sz->num == floor(sz->num)) {
            f->listed_size = (long long)sz->num;
            if (!valid) f->listing_match = f->size == f->listed_size;
            else if (f->size != f->listed_size) f->listing_match = 0;
        }
        break;
    }
    return true;
}

static bool cache_walk(hf_cache *c, const char *dir, const char *repo,
                       const char *base, const char *rel, bool sizes_only,
                       jv *listing, int depth) {
    char *path = *rel ? cache_join(base, rel) : strdup(base);
    if (!path) return false;
    plat_dir *dp = plat_opendir(path);
    if (!dp) { bool ok = cache_error(c, path, "cannot read directory"); free(path); return ok; }
    bool ok = true;
    const char *entry;
    while (ok && (entry = plat_readdir(dp))) {
        if (!strcmp(entry, ".") || !strcmp(entry, "..")) continue;
        char *name = *rel ? cache_join(rel, entry) : strdup(entry);
        char *child = cache_join(path, entry);
        if (!name || !child) { free(name); free(child); ok = false; break; }
        // Repo names in cached listings always use '/', including on Windows.
        for (char *s = name; *s; s++) if (*s == HF_SEP) *s = '/';
        plat_stat_t st;
        bool link;
        if (plat_stat_nofollow(child, &st, &link) != 0)
            ok = cache_error(c, child, "cannot read metadata");
        else if (!link && S_ISDIR(st.st_mode)) {
            if (depth >= 128) ok = cache_error(c, child, "directory nesting limit reached");
            else ok = cache_walk(c, dir, repo, base, name, sizes_only, listing, depth + 1);
        } else if (!link && S_ISREG(st.st_mode) && ends_with_ci(name, ".gguf"))
            ok = cache_add(c, dir, repo, name, child, sizes_only, listing, &st);
        free(name); free(child);
        // The next readdir resets errno; unrelated file operations cannot
        // manufacture a directory-read error at EOF.
    }
    if (ok && errno) ok = cache_error(c, path, "directory enumeration failed");
    plat_closedir(dp); free(path);
    return ok;
}

// Flattening alone cannot recover owner/repo: either component can contain
// '--'. Accept only an explicit cached listing id that maps back to this dir.
static const char *cache_repo_id(jv *listing, const char *dir) {
    const char *id = jv_str(jv_get(listing, "id"), NULL);
    const char *slash = id ? strchr(id, '/') : NULL;
    if (!slash || strchr(slash + 1, '/')) return NULL;
    size_t n = (size_t)(slash - id);
    if (!safe_repo_segment(id, n) || !safe_repo_segment(slash + 1, strlen(slash + 1))) return NULL;
    return strlen(dir) == strlen(id) + 1 && !strncmp(dir, id, n) &&
           dir[n] == '-' && dir[n + 1] == '-' && !strcmp(dir + n + 2, slash + 1) ? id : NULL;
}

static int cache_model_cmp(const void *a, const void *b) {
    const hf_cached_model *x = a, *y = b;
    int c = strcmp(x->cache_dir, y->cache_dir);
    return c ? c : strcmp(x->files[0].name, y->files[0].name);
}

// Fixed-width part numbers sort in numeric order. Group present siblings,
// including an orphan later part whose first part is absent.
static bool cache_group(hf_cache *c) {
    for (int i = 0; i < c->n; i++) {
        hf_cached_model *m = &c->models[i];
        unsigned part, count;
        size_t prefix;
        const char *name = m->files[0].name;
        if (!part_suffix(name, &part, &count, &prefix)) continue;
        m->parts = count;
        size_t offset = strlen(m->path) - strlen(name) + prefix + 1;
        memcpy(m->path + offset, "00001", 5);
        for (int j = 0; j < i; j++) {
            hf_cached_model *g = &c->models[j];
            if (!g->n || strcmp(g->path, m->path)) continue;
            if (g->size > LLONG_MAX - m->size) return false;
            hf_cached_file *files = realloc(g->files, sizeof *files * (size_t)(g->n + 1));
            if (!files) return false;
            g->files = files;
            g->files[g->n++] = m->files[0];
            g->size += m->size;
            free(m->files); free(m->path); free(m->cache_dir); free(m->repo);
            memset(m, 0, sizeof *m);
            break;
        }
    }
    int n = 0;
    for (int i = 0; i < c->n; i++) {
        hf_cached_model *m = &c->models[i];
        if (!m->n) continue;
        m->complete = (unsigned)m->n == m->parts;
        if (n != i) { c->models[n] = *m; memset(m, 0, sizeof *m); }
        n++;
    }
    c->n = n;
    return true;
}

bool hf_cache_read(bool sizes_only, hf_cache *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c); err[0] = 0;
    char root[1024];
    if (!cache_root(root, sizeof root)) { snprintf(err, cap, "no cache directory: set RUNNER_HF_CACHE"); return false; }
    c->root = strdup(root);
    if (!c->root) goto oom;
    plat_stat_t st;
    bool link;
    int sr = plat_stat_nofollow(root, &st, &link);
    if (sr != 0 && errno == ENOENT) return true;
    if (sr != 0 || link || !S_ISDIR(st.st_mode)) {
        if (!cache_error(c, root, "cache root is not a readable directory (links are not followed)")) goto oom;
        return true;
    }
    plat_dir *dp = plat_opendir(root);
    if (!dp) {
        if (!cache_error(c, root, "cannot read cache root")) goto oom;
        return true;
    }
    bool ok = true;
    const char *entry;
    while (ok && (entry = plat_readdir(dp))) {
        if (!strcmp(entry, ".") || !strcmp(entry, "..") || !strstr(entry, "--")) continue;
        char *dir = strdup(entry), *base = cache_join(root, entry);
        if (!dir || !base) { free(dir); free(base); ok = false; break; }
        if (plat_stat_nofollow(base, &st, &link) != 0) ok = cache_error(c, base, "cannot read metadata");
        else if (!link && S_ISDIR(st.st_mode)) {
            char *listpath = cache_join(base, ".files.json");
            size_t n = 0;
            plat_stat_t lst;
            bool listing_link = false;
            char *text = listpath && plat_stat_nofollow(listpath, &lst, &listing_link) == 0 &&
                         !listing_link && S_ISREG(lst.st_mode) ?
                         plat_read_file(listpath, 8 * 1024 * 1024, &n) : NULL;
            jv *listing = text ? json_parse(text, n) : NULL;
            free(text); free(listpath);
            // Missing/malformed/stale listing cannot hide actual cached bytes.
            ok = cache_walk(c, dir, cache_repo_id(listing, dir), base, "", sizes_only, listing, 0);
            jv_free(listing);
        }
        free(dir); free(base);
    }
    if (ok && errno) ok = cache_error(c, root, "cache enumeration failed");
    plat_closedir(dp);
    if (!ok) goto oom;
    if (c->n > 1) qsort(c->models, (size_t)c->n, sizeof *c->models, cache_model_cmp);
    if (!cache_group(c)) goto oom;
    return true;
oom:
    snprintf(err, cap, "cannot allocate or represent cache inventory");
    return false;
}
