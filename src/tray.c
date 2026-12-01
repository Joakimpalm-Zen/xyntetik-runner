// Tray controller core — see tray.h. Portable C; no GUI includes here.
// glibc declares POSIX_SPAWN_SETSID (tray_ensure_running) only under _GNU_SOURCE, which -std=gnu11 alone does not
// define: without it the spawned tray stayed in the terminal's session and died of SIGHUP with the run that raised it
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "tray.h"
#include "compat.h"
#include "instances.h"
#include "json.h"
#include "runner.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <process.h>
#include <io.h>
#define getpid _getpid
typedef SOCKET sock_t;
#define sock_close closesocket
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#if defined(__linux__) && !defined(POSIX_SPAWN_SETSID)
// loud, not compiled out: without the flag a tray raised from a terminal shares its session and dies with it
#error "POSIX_SPAWN_SETSID is not declared (glibc needs _GNU_SOURCE, defined above): the tray would die with its terminal"
#endif
typedef int sock_t;
#define INVALID_SOCKET (-1)
#define sock_close close
#endif

#ifdef RUNNER_TEST_TRAY_HTTP
// Make stream short writes deterministic in the tray-core transport gate.
// Defined before the macro so the underlying call remains the real send().
static int tray_test_send(sock_t s, const char *buf, int n, int flags) {
    const char *chunk = getenv("RUNNER_TEST_TRAY_SEND_CHUNK");
    int max = chunk ? atoi(chunk) : 0;
    if (max > 0 && n > max) n = max;
    return (int)send(s, buf, n, flags);
}
#define send(s, buf, n, flags) tray_test_send((s), (buf), (int)(n), (flags))
#endif

// ------------------------------------------------------------------ config

// <config_dir>/config.json — sibling of instances/. Format:
// {"last_model": "...", "last_args": "...", "port": 8080}
// last_args is a space-split argv tail appended to the managed spawn; the
// calibration profiles will write this same field later (the whole seam).
static struct {
    char last_model[1024];
    char last_args[512];
    int  port;
} g_cfg = { "", "", 8080 };

static void cfg_path(char *out, size_t cap) {
    const char *d = instances_dir();  // ensures the tree exists
    if (!d) { out[0] = 0; return; }
    // instances_dir returns <root>/instances; config sits at <root>
    size_t l = strlen(d);
    const char *tail =
#ifdef _WIN32
        "\\instances";
#else
        "/instances";
#endif
    size_t tl = strlen(tail);
    if (l > tl && strcmp(d + l - tl, tail) == 0) l -= tl;
    snprintf(out, cap, "%.*s%cconfig.json", (int)l, d,
#ifdef _WIN32
             '\\'
#else
             '/'
#endif
    );
}

// What the loaded config was read from. The tray used to load once per
// process, so a hand-edited config.json needed a tray restart to take effect
// (workmac issue 5) — and the config is exactly the file a person edits by
// hand, since it is where a model path and port live.
//
// Size is compared alongside the timestamp because st_mtime is whole seconds
// on some filesystems: an edit landing in the same second as our read is
// invisible to the timestamp alone, and a config edit almost always changes
// the length.
static bool   g_cfg_loaded = false;
static time_t g_cfg_mtime = 0;
static long   g_cfg_size = -1;

// True when the file on disk differs from what g_cfg holds. A config that
// cannot be stat'd (deleted, or never written) counts as unchanged: the last
// known-good values are better than blanking the menu.
static bool cfg_is_stale(const char *path) {
    plat_stat_t st;
    if (!path[0] || plat_stat(path, &st) != 0) return false;
    if (g_cfg_loaded && st.st_mtime == g_cfg_mtime &&
        (long)st.st_size == g_cfg_size) return false;
    return true;
}

static void cfg_stamp(const char *path) {
    plat_stat_t st;
    if (plat_stat(path, &st) != 0) return;
    g_cfg_mtime = st.st_mtime;
    g_cfg_size  = (long)st.st_size;
    g_cfg_loaded = true;
}

static void cfg_load(void) {
    char path[1200];
    cfg_path(path, sizeof path);
    if (g_cfg_loaded && !cfg_is_stale(path)) return;
    g_cfg_loaded = true;
    FILE *f = path[0] ? plat_fopen(path, "rb") : NULL;
    if (!f) return;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    bool complete = n < sizeof buf - 1 || fgetc(f) == EOF;
    // fclose must not sit behind the ferror predicate: fopen can succeed for
    // a directory/special file and the later read can fail, but that stream
    // still owns a descriptor which every menu refresh would otherwise leak.
    bool read_ok = !ferror(f);
    if (fclose(f) != 0) read_ok = false;
    if (!complete || !read_ok) return;
    buf[n] = 0;
    jv *v = json_parse(buf, n);
    if (!v || v->type != J_OBJ) { jv_free(v); return; }

    jv *model_v = jv_get(v, "last_model");
    jv *args_v  = jv_get(v, "last_args");
    jv *port_v  = jv_get(v, "port");
    const char *model = model_v ? jv_str(model_v, NULL) : "";
    const char *args  = args_v ? jv_str(args_v, NULL) : "";
    double port_d = port_v ? jv_num(port_v, -1) : 8080;
    if (!model || !args || strlen(model) >= sizeof g_cfg.last_model ||
        strlen(args) >= sizeof g_cfg.last_args || port_d < 1 ||
        port_d > 65535 || port_d != (double)(int)port_d) {
        jv_free(v);
        return;
    }
    snprintf(g_cfg.last_model, sizeof g_cfg.last_model, "%s", model);
    snprintf(g_cfg.last_args, sizeof g_cfg.last_args, "%s", args);
    g_cfg.port = (int)port_d;
    jv_free(v);
    cfg_stamp(path);
}

static bool cfg_save(void) {
    char path[1200];
    cfg_path(path, sizeof path);
    if (!path[0]) return false;
    sbuf b = {0};
    sb_lit(&b, "{\"last_model\": \"");
    sb_esc(&b, g_cfg.last_model, strlen(g_cfg.last_model));
    sb_lit(&b, "\", \"last_args\": \"");
    sb_esc(&b, g_cfg.last_args, strlen(g_cfg.last_args));
    sb_fmt(&b, "\", \"port\": %d}\n", g_cfg.port);
    if (b.failed) { free(b.s); return false; }

    size_t tmp_cap = strlen(path) + 64;
    char *tmp = malloc(tmp_cap);
    if (!tmp) { free(b.s); return false; }
    bool made = false;
    FILE *f = plat_fopen_partial(path, "partial", tmp, tmp_cap, &made);
    if (!f) { free(tmp); free(b.s); return false; }
    bool ok = fwrite(b.s, 1, b.n, f) == b.n && fflush(f) == 0;
    if (ok) {
#ifdef _WIN32
        ok = _commit(_fileno(f)) == 0;
#else
        ok = fsync(fileno(f)) == 0;
#endif
    }
    if (fclose(f) != 0) ok = false;
    free(b.s);
#ifdef RUNNER_TEST_TRAY_HTTP
    if (getenv("RUNNER_TEST_TRAY_CONFIG_INSTALL_FAIL")) ok = false;
#endif
    if (ok) ok = plat_replace_file(tmp, path);
    if (!ok && made) plat_remove(tmp);
    free(tmp);
    if (!ok) return false;

    // Our own write is not an external edit. Re-stamping here keeps the next
    // menu build from re-reading a file whose contents it already holds.
    cfg_stamp(path);
    return true;
}

// --------------------------------------------------------- managed process

static long g_managed_pid = 0;
static bool g_managed_spawned = false;  // spawned since the last user stop
static bool g_quit = false;
// R4.12.24: the startup lease on the managed port, the one the Suite and the
// Python client's ManagedRunner take, so no two of them launch a Runner on
// one port. Held from the spawn until the managed Runner is gone. A refused
// start records the holder (0 when it names none) for the menu; -1 = none.
static runner_lease g_lease;
static long g_lease_refused = -1;

// Is the configured model still on disk? Publishing a checkpoint and
// reclaiming the local copy is routine, and it silently arms a config that can
// never start again. Checked rather than remembered, so restoring the file
// heals the menu with no bookkeeping.
static bool model_file_present(void) {
    if (!g_cfg.last_model[0]) return false;
    plat_stat_t st;
    return plat_stat(g_cfg.last_model, &st) == 0 && S_ISREG(st.st_mode);
}

#ifndef _WIN32
// The openers "View log" started: children of the tray, which exit as soon
// as they have handed the file over. Reaped at each menu build and before
// the next one starts, so none stays defunct for the tray's lifetime
// (R6.68.95). One that is still running keeps its slot; with every slot
// taken a new one goes unrecorded, as they all did.
static pid_t g_openers[8];
static void openers_reap(void) {
    for (size_t i = 0; i < sizeof g_openers / sizeof *g_openers; i++)
        if (g_openers[i] > 0 && waitpid(g_openers[i], NULL, WNOHANG) != 0)
            g_openers[i] = 0;   // reaped, or no longer ours to wait for
}
#endif

// Managed-instance lifecycle, derived — never stored — so the menu can't
// show a state the world has moved past. STARTING = the child process is
// alive but has not yet registered (model still loading); EXITED = it died
// without the user stopping it (start failure or crash), which keeps a
// "view log" row up until the user starts again; MISSING = the configured
// model no longer exists, so no start can succeed and calling it an exit
// would blame the engine for a stale pointer.
enum { MG_OFF, MG_STARTING, MG_RUNNING, MG_EXITED, MG_MISSING };

static int managed_state(const instance_rec *recs, int nrecs) {
#ifndef _WIN32
    // reap a dead child, else the zombie still answers kill(pid, 0)
    if (g_managed_pid > 0) waitpid((pid_t)g_managed_pid, NULL, WNOHANG);
    openers_reap();
#endif
    // the Runner the lease was taken for has ended: another launcher may
    // start one now
    if (g_lease.held && (g_managed_pid <= 0 || !instance_pid_alive(g_managed_pid)))
        runner_lease_release(&g_lease);
    if (g_managed_pid <= 0) {
        // Derived exactly like the rest: a missing model outranks "exited",
        // because it explains the exit and survives it.
        if (g_cfg.last_model[0] && !model_file_present()) return MG_MISSING;
        return g_managed_spawned ? MG_EXITED : MG_OFF;
    }
    if (!instance_pid_alive(g_managed_pid))
        return MG_EXITED;
    for (int i = 0; i < nrecs; i++)
        if (recs[i].pid == g_managed_pid) return MG_RUNNING;
    return MG_STARTING;
}

// <root>/managed.log — the spawned server's stdout+stderr, truncated on
// each start, so "it exited" always has a story next to it.
static void log_path(char *out, size_t cap) {
    const char *d = instances_dir();
    if (!d) { out[0] = 0; return; }
    size_t l = strlen(d);
#ifdef _WIN32
    const char *tail = "\\instances";
#else
    const char *tail = "/instances";
#endif
    size_t tl = strlen(tail);
    if (l > tl && strcmp(d + l - tl, tail) == 0) l -= tl;
    snprintf(out, cap, "%.*s%cmanaged.log", (int)l, d,
#ifdef _WIN32
             '\\'
#else
             '/'
#endif
    );
}

#ifdef _WIN32
// CreateProcessW over a UTF-8 command line: the narrow call reads it in the
// ANSI code page (compat.h), and a model path it cannot spell named no file.
// `out` (or INVALID_HANDLE_VALUE) becomes the child's stdout and stderr.
static bool tray_create_process(const char *cmd, bool inherit, DWORD flags,
                                HANDLE out, PROCESS_INFORMATION *pi) {
    // writable, as CreateProcessW asks
    int n = MultiByteToWideChar(CP_UTF8, 0, cmd, -1, NULL, 0);
    wchar_t *w = n > 0 ? malloc((size_t)n * sizeof *w) : NULL;
    if (!w || MultiByteToWideChar(CP_UTF8, 0, cmd, -1, w, n) != n) { free(w); return false; }
    STARTUPINFOW si = { .cb = sizeof si };
    if (out != INVALID_HANDLE_VALUE) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = si.hStdError = out;
    }
    bool ok = CreateProcessW(NULL, w, NULL, NULL, inherit, flags, NULL, NULL, &si, pi) != 0;
    free(w);
    return ok;
}
#endif

static void open_log(void) {
    char lp[1200];
    log_path(lp, sizeof lp);
    if (!lp[0]) return;
#ifdef _WIN32
    char cmd[1400];
    snprintf(cmd, sizeof cmd, "notepad.exe \"%s\"", lp);
    PROCESS_INFORMATION pi;
    if (tray_create_process(cmd, false, 0, INVALID_HANDLE_VALUE, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
#else
    // Pass the path as an argv element, never shell text. Besides avoiding
    // injection, this handles quotes, dollars and spaces without an escaping
    // language between the tray and the platform opener.
#ifdef __APPLE__
    char *argv[] = { (char *)"open", lp, NULL };
#else
    char *argv[] = { (char *)"xdg-open", lp, NULL };
#endif
#ifdef RUNNER_TEST_TRAY_HTTP
    // the tray-core gate names a harmless opener: a test opens nothing
    if (getenv("RUNNER_TEST_TRAY_OPENER")) argv[0] = getenv("RUNNER_TEST_TRAY_OPENER");
#endif
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);
    pid_t pid;
    openers_reap();
    if (posix_spawnp(&pid, argv[0], &fa, NULL, argv, environ) == 0)
        for (size_t i = 0; i < sizeof g_openers / sizeof *g_openers; i++)
            if (!g_openers[i]) { g_openers[i] = pid; break; }
    posix_spawn_file_actions_destroy(&fa);
#endif
}

static void self_exe(char *out, size_t cap);

static void spawn_managed(void) {
    cfg_load();
    if (!g_cfg.last_model[0]) return;
    // Refuse a spawn that cannot succeed. Letting it run would fail at GGUF
    // open and land in MG_EXITED, which is indistinguishable from a crash and
    // sends the user to the log for a cause the menu already knows.
    if (!model_file_present()) return;
    // One launcher per port. Best-effort like the registry: with no state
    // root to hold a lease in, the port bind is the only arbiter, as before.
    char lease_path[1100];
    if (!g_lease.held && runner_lease_path(g_cfg.port, lease_path, sizeof lease_path)) {
        if (!runner_lease_acquire(&g_lease, lease_path)) {
            g_lease_refused = runner_lease_holder(lease_path);
            return;
        }
    }
    g_lease_refused = -1;
    bool spawned = false;
    char exe[1200];
    self_exe(exe, sizeof exe);
    char portbuf[16];
    snprintf(portbuf, sizeof portbuf, "%d", g_cfg.port);

    // argv: exe --serve -m model --port N [split last_args...]
    char *argv[40];
    int ac = 0;
    argv[ac++] = exe;
    argv[ac++] = "--serve";
    argv[ac++] = "-m";
    argv[ac++] = g_cfg.last_model;
    argv[ac++] = "--port";
    argv[ac++] = portbuf;
    static char args_copy[512];
    snprintf(args_copy, sizeof args_copy, "%s", g_cfg.last_args);
    for (char *t = strtok(args_copy, " "); t && ac < 38; t = strtok(NULL, " "))
        argv[ac++] = t;
    argv[ac] = NULL;

    char lp[1200];
    log_path(lp, sizeof lp);

#ifdef _WIN32
    // rebuild a command line; CreateProcess wants one string
    //
    // The bounded strncat idiom below could not overflow, but it TRUNCATED in
    // silence, and a truncated command line is not a shorter version of the
    // request -- it is a different request. The buffer is 2600 bytes against
    // an exe path of up to 1200, a model path of up to 1024 and 512 bytes of
    // extra args, so a fully populated config exceeds it. Losing the tail
    // drops whichever flags came last, and a cut inside an argument leaves an
    // unbalanced quote that shifts how CreateProcess splits everything after
    // it. Either way the tray would report a managed server running a
    // configuration the user never asked for.
    //
    // Refused instead, which is the same call the model_file_present() check
    // above already makes: a spawn that cannot do what was asked does not
    // happen.
    char cmd[2600] = "";
    size_t cmd_used = 0;
    bool cmd_overflow = false;
    for (int i = 0; argv[i]; i++) {
        int n = snprintf(cmd + cmd_used, sizeof cmd - cmd_used, "\"%s\" ",
                         argv[i]);
        if (n < 0 || (size_t)n >= sizeof cmd - cmd_used) {
            cmd_overflow = true;
            break;
        }
        cmd_used += (size_t)n;
    }
    if (cmd_overflow) {
        fprintf(stderr, "tray: refusing to start — the command line for this "
                "configuration does not fit; shorten the model path or the "
                "extra arguments\n");
        runner_lease_release(&g_lease);
        return;
    }
    SECURITY_ATTRIBUTES sa = { sizeof sa, NULL, TRUE };
    HANDLE hlog = lp[0] ? plat_create_file(lp, GENERIC_WRITE, FILE_SHARE_READ, &sa,
                                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL)
                        : INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi;
    if (tray_create_process(cmd, hlog != INVALID_HANDLE_VALUE,
                            CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP, hlog, &pi)) {
        g_managed_pid = (long)pi.dwProcessId;
        g_managed_spawned = true;
        spawned = true;
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    if (hlog != INVALID_HANDLE_VALUE) CloseHandle(hlog);
#else
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (lp[0]) {
        posix_spawn_file_actions_addopen(&fa, 1, lp,
                                         O_WRONLY | O_CREAT | O_TRUNC, 0644);
        posix_spawn_file_actions_adddup2(&fa, 1, 2);
    }
    pid_t pid;
    if (posix_spawn(&pid, exe, &fa, NULL, argv, environ) == 0) {
        g_managed_pid = (long)pid;
        g_managed_spawned = true;
        spawned = true;
    }
    posix_spawn_file_actions_destroy(&fa);
#endif
    if (!spawned) runner_lease_release(&g_lease);
}

// Graceful-then-firm stop. The 3 s escalation runs inline: stopping is a
// user-initiated action and the runner responds to TERM in well under a
// second; the wait is bounded either way.
static void stop_pid(long pid) {
    if (pid <= 0) return;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, (DWORD)pid);
    if (!h) return;
    // no portable graceful signal for a console process from outside its
    // group: v1 documents TerminateProcess (records are swept either way)
    TerminateProcess(h, 0);
    WaitForSingleObject(h, 3000);
    CloseHandle(h);
#else
    kill((pid_t)pid, SIGTERM);
    bool mine = pid == g_managed_pid, reaped = false;
    for (int i = 0; i < 30; i++) {
        // our own child MUST be reaped here, not just observed dead — a
        // WNOHANG probe that races the kill leaves a zombie nobody ever
        // waits on again (found live: permanent ghost row in the menu)
        if (mine) {
            pid_t w = waitpid((pid_t)pid, NULL, WNOHANG);
            if (w == (pid_t)pid || (w == -1 && errno == ECHILD)) {
                reaped = true;  // dead and reaped (here or by managed_state)
                break;
            }
        }
        if (!mine && !instance_pid_alive(pid)) break;
        struct timespec ts = { 0, 100 * 1000 * 1000 };
        nanosleep(&ts, NULL);
    }
    if (!reaped) {
        if (instance_pid_alive(pid)) kill((pid_t)pid, SIGKILL);
        // blocking wait is safe after SIGKILL: death is guaranteed, and it
        // closes the reap race for good
        if (mine) waitpid((pid_t)pid, NULL, 0);
    }
#endif
    if (pid == g_managed_pid) {
        g_managed_pid = 0;
        runner_lease_release(&g_lease);
    }
}

static void self_exe(char *out, size_t cap) {
#ifdef _WIN32
    char *p = plat_executable_path();
    snprintf(out, cap, "%s", p ? p : "runner");
    free(p);
#elif defined(__APPLE__)
    extern int _NSGetExecutablePath(char *, unsigned int *);
    unsigned int sz = (unsigned int)cap;
    if (_NSGetExecutablePath(out, &sz) != 0) snprintf(out, cap, "runner");
#else
    ssize_t n = readlink("/proc/self/exe", out, cap - 1);
    if (n > 0) out[n] = 0; else snprintf(out, cap, "runner");
#endif
}

// ---------------------------------------------------- swap-serve enrichment

// One loopback GET, best-effort: fills `out` with the raw response (headers
// included) and returns false on any failure. Shared by the model list and the
// activity poll so there is one timeout policy and one socket teardown path.
static bool tray_send_all(sock_t s, const char *buf, int n) {
    while (n > 0) {
        int sent = (int)send(s, buf, n, 0);
        if (sent > 0) {
            buf += sent;
            n -= sent;
            continue;
        }
#ifdef _WIN32
        if (sent < 0 && WSAGetLastError() == WSAEINTR) continue;
#else
        if (sent < 0 && errno == EINTR) continue;
#endif
        return false;
    }
    return true;
}

static bool http_get_loopback(int port, const char *path, char *out, int cap) {
    if (!path || !out || cap < 2 || port < 1 || port > 65535) return false;
#ifdef _WIN32
    static bool wsa_up = false;
    if (!wsa_up) { WSADATA w; wsa_up = WSAStartup(MAKEWORD(2, 2), &w) == 0; }
    if (!wsa_up) return false;
#endif
    sock_t s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return false;
#ifdef _WIN32
    DWORD tmo = 500;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tmo, sizeof tmo);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tmo, sizeof tmo);
#else
    struct timeval tv = { 0, 500 * 1000 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(s, (struct sockaddr *)&a, sizeof a) != 0) { sock_close(s); return false; }

    char req[160];
    int rl = snprintf(req, sizeof req,
                      "GET %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
                      "Connection: close\r\n\r\n", path, port);
    if (rl < 0 || rl >= (int)sizeof req || !tray_send_all(s, req, rl)) {
        sock_close(s);
        return false;
    }

    int n = 0;
    bool clean_close = false;
    while (n < cap - 1) {
        int r = (int)recv(s, out + n, cap - 1 - n, 0);
        if (r > 0) { n += r; continue; }
        if (r == 0) { clean_close = true; break; }
#ifdef _WIN32
        if (WSAGetLastError() == WSAEINTR) continue;
#else
        if (errno == EINTR) continue;
#endif
        break;
    }
    sock_close(s);
    out[n] = 0;
    return clean_close && n > 0;
}

#ifdef RUNNER_TEST_TRAY_HTTP
bool tray_http_get_for_test(int port, const char *path, char *out, int cap) {
    return http_get_loopback(port, path, out, cap);
}
#endif

// A swap-mode server registers with an empty models list (models come and go
// at runtime), so the menu asks the instance itself and parses the ids.
static int fetch_served_models(int port, char names[][128], int cap) {
    char buf[16384];
    if (!http_get_loopback(port, "/v1/models", buf, sizeof buf)) return 0;
    char *body = strstr(buf, "\r\n\r\n");
    if (!body) return 0;
    jv *v = json_parse(body + 4, strlen(body + 4));
    if (!v) return 0;
    int out = 0;
    jv *data = jv_get(v, "data");
    if (data && data->type == J_ARR)
        for (int i = 0; i < data->n && out < cap; i++) {
            const char *id = jv_str(jv_get(data->items[i], "id"), NULL);
            if (id) snprintf(names[out++], 128, "%s", id);
        }
    jv_free(v);
    return out;
}

// ------------------------------------------------------------------- menu

static void label_copy(char *out, size_t cap, const char *text) {
    if (!cap) return;
    size_t n = strlen(text);
    if (n >= cap) n = cap - 1;
    memcpy(out, text, n);
    out[n] = 0;
}

// A label is text. Every row is written into a fixed buffer, and a name too
// long for it is cut where the buffer ends, which can be inside a UTF-8
// character: what is left is not a string (AppKit makes no NSString of it,
// and a menu item with no title raises). The cut is always at the tail, so
// the tail is where an unfinished character is dropped (R6.68.102).
static void utf8_trim_tail(char *s) {
    size_t n = strlen(s), i = n;
    // back over at most three continuation bytes to the character's first byte
    while (i > 0 && n - i < 3 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) i--;
    if (i == 0) return;
    unsigned char lead = (unsigned char)s[i - 1];
    size_t want = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (want > 1 && n - (i - 1) < want) s[i - 1] = 0;
}

// The next row of tray_menu_build: a slot of the caller's array while it has
// room, else `overflow`, so the text written into the row afterwards always
// has somewhere to go.
static tray_item *tray_put(tray_item *it, int cap, int *n, tray_item *overflow, tray_item v) {
    tray_item *row = *n < cap ? &it[(*n)++] : overflow;
    *row = v;
    return row;
}

int tray_menu_build(tray_item *it, int cap) {
    cfg_load();
    int n = 0;
    // Every row's text is written by the snprintf that FOLLOWS it, so a row
    // the caller's array cannot hold still needs somewhere to be written.
    // Without `overflow` those writes landed on it[n-1] — re-labelling the
    // last row that was actually placed, which is how a row reading "Quit
    // controller" could carry a Stop action — and on it[0]/it[-1], outside
    // the array entirely, when cap was 0.
    tray_item overflow, *row = &overflow;

    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL, .action = TRAY_ACT_NONE});
    snprintf(row->label, sizeof row->label, "xyntetik-runner %s", RUNNER_VERSION);
    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SEP});

    int ni = 0;
    instance_rec *recs = instances_list(&ni);
    int st = managed_state(recs, ni);

    // the tray's own record is bookkeeping (single-instance guard), not a
    // runner the user can manage — never show it as an instance row
    int shown = 0;
    for (int i = 0; i < ni; i++)
        if (strcmp(recs[i].mode, "tray") != 0) shown++;

    if (shown == 0 && st != MG_STARTING && st != MG_EXITED && st != MG_MISSING) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        snprintf(row->label, sizeof row->label, "no runners active");
    }
    if (st == MG_MISSING) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        snprintf(row->label, sizeof row->label,
                 "⚠ model file missing: %.470s", plat_path_base(g_cfg.last_model));
    }
    if (g_lease_refused >= 0 && (st == MG_OFF || st == MG_EXITED)) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        if (g_lease_refused > 0)
            snprintf(row->label, sizeof row->label,
                     "⚠ port %d is held by another launcher (pid %ld)",
                     g_cfg.port, g_lease_refused);
        else
            snprintf(row->label, sizeof row->label,
                     "⚠ port %d is held by another launcher", g_cfg.port);
    }
    if (st == MG_STARTING) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        snprintf(row->label, sizeof row->label,
                 "● starting %.470s… (loading model)", plat_path_base(g_cfg.last_model));
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SUB_BEGIN});
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_STOP_INSTANCE,
            .arg = g_managed_pid});
        snprintf(row->label, sizeof row->label, "Cancel start");
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SUB_END});
    }
    if (st == MG_EXITED) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        snprintf(row->label, sizeof row->label,
                 "⚠ default runner exited (failed start or crash)");
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_OPEN_LOG});
        snprintf(row->label, sizeof row->label, "View log");
    }
    for (int i = 0; i < ni; i++) {
        if (strcmp(recs[i].mode, "tray") == 0) continue;
        bool managed = recs[i].pid == g_managed_pid;
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        if (recs[i].port > 0)
            snprintf(row->label, sizeof row->label, "%s%s  ·  :%d  ·  pid %ld",
                     managed ? "● " : "", recs[i].mode, recs[i].port, recs[i].pid);
        else
            snprintf(row->label, sizeof row->label, "%s%s  ·  pid %ld",
                     managed ? "● " : "", recs[i].mode, recs[i].pid);
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SUB_BEGIN});
        for (int m = 0; m < recs[i].n_models; m++) {
            row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
            snprintf(row->label, sizeof row->label, "%s", recs[i].model_names[m]);
        }
        if (recs[i].n_models == 0 && recs[i].port > 0) {
            // swap-mode server: registry has no static list, ask the API
            static char served[16][128];
            int ns = fetch_served_models(recs[i].port, served, 16);
            for (int m = 0; m < ns; m++) {
                row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
                label_copy(row->label, sizeof row->label, served[m]);
            }
            if (ns == 0) {
                row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
                snprintf(row->label, sizeof row->label, "(no model resident)");
            }
        }
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_STOP_INSTANCE, .arg = recs[i].pid});
        snprintf(row->label, sizeof row->label, "Stop");
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SUB_END});
    }
    instances_list_free(recs, ni);

    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SEP});
    if (st == MG_RUNNING) {
        // the ● row above carries Stop; a live Start row here would just
        // be a silent no-op, which reads as "nothing happened"
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        snprintf(row->label, sizeof row->label,
                 "Default runner: running on :%d", g_cfg.port);
    } else if (st == MG_STARTING) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_LABEL});
        snprintf(row->label, sizeof row->label, "Default runner: starting…");
    } else if (st == MG_MISSING) {
        // No Start row: it could only ever fail. Offer the fix instead.
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_PICK_MODEL});
        snprintf(row->label, sizeof row->label,
                 "Choose another model… (%.470s is gone)",
                 plat_path_base(g_cfg.last_model));
    } else if (g_cfg.last_model[0]) {
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_START_MANAGED});
        snprintf(row->label, sizeof row->label, "%s default runner (%.470s)",
                 st == MG_EXITED ? "Restart" : "Start",
                 plat_path_base(g_cfg.last_model));
    } else {
        // This row is about the tray's OWN saved default, and the rows above
        // list every runner on the machine however it was started: a label
        // saying "no model configured" beside a running server read as a
        // contradiction. Name the act instead.
        row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_PICK_MODEL});
        snprintf(row->label, sizeof row->label, "Configure default runner…");
    }
    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_PICK_MODEL});
    snprintf(row->label, sizeof row->label, "Choose model…");
    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_CHECK, .action = TRAY_ACT_TOGGLE_AUTOSTART,
        .checked = tray_platform_autostart_get()});
    snprintf(row->label, sizeof row->label, "Launch at login");
    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_SEP});
    row = tray_put(it, cap, &n, &overflow, (tray_item){.kind = TRAY_K_ACTION, .action = TRAY_ACT_QUIT});
    snprintf(row->label, sizeof row->label, "Quit controller");
    for (int i = 0; i < n; i++) utf8_trim_tail(it[i].label);
    return n;
}

void tray_menu_act(int action, long arg, const char *text) {
    switch (action) {
    case TRAY_ACT_START_MANAGED:
#ifndef _WIN32
        if (g_managed_pid > 0) waitpid((pid_t)g_managed_pid, NULL, WNOHANG);
#endif
        if (g_managed_pid && instance_pid_alive(g_managed_pid)) break;
        spawn_managed();
        break;
    case TRAY_ACT_PICK_MODEL:
        if (text && *text) {
            char previous[sizeof g_cfg.last_model];
            snprintf(previous, sizeof previous, "%s", g_cfg.last_model);
            snprintf(g_cfg.last_model, sizeof g_cfg.last_model, "%s", text);
            if (!cfg_save()) {
                snprintf(g_cfg.last_model, sizeof g_cfg.last_model, "%s", previous);
                fprintf(stderr, "error: could not save tray configuration\n");
                break;
            }
            if (!g_managed_pid || !instance_pid_alive(g_managed_pid))
                spawn_managed();
        }
        break;
    case TRAY_ACT_STOP_INSTANCE:
        // a user-initiated stop of the managed instance is not a failure:
        // drop the spawned flag so no "exited" warning lingers
        if (arg == g_managed_pid) g_managed_spawned = false;
        stop_pid(arg);
        break;
    case TRAY_ACT_TOGGLE_AUTOSTART:
        tray_platform_autostart_set(!tray_platform_autostart_get());
        break;
    case TRAY_ACT_OPEN_LOG:
        open_log();
        break;
    case TRAY_ACT_QUIT:
        // desktop-managed semantics: quitting the controller stops the
        // instance it manages — and ONLY that one
        g_managed_spawned = false;
        if (g_managed_pid) stop_pid(g_managed_pid);
        g_quit = true;
        break;
    }
}

void tray_ensure_running(void) {
    // a tray holds the lock from its first moment, before its record exists
    if (instances_tray_lock_busy()) return;
    int n = 0;
    instance_rec *r = instances_list(&n);
    bool have_tray = false;
    for (int i = 0; i < n; i++)
        if (strcmp(r[i].mode, "tray") == 0) have_tray = true;
    instances_list_free(r, n);
    if (have_tray) return;
    // R9.5: a registry that cannot be written gives no tray. The tray could not
    // record itself, so every later launch would find none and start another.
    if (!instances_writable()) {
        const char *dir = instances_dir();
        fprintf(stderr, "tray: not started: the instance registry (%s) cannot be written, "
                        "and without it every launch would start another tray\n",
                dir ? dir : "no registry directory");
        return;
    }

    char exe[1200];
    self_exe(exe, sizeof exe);

#ifdef _WIN32
    char cmd[1400];
    snprintf(cmd, sizeof cmd, "\"%s\" --tray", exe);
    PROCESS_INFORMATION pi;
    // DETACHED_PROCESS: no console of its own and none inherited, so a tray
    // launched beside a server does not scribble over the server's output
    if (tray_create_process(cmd, false, DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                            INVALID_HANDLE_VALUE, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
#else
    char *argv[] = { exe, (char *)"--tray", NULL };
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    // stdio to /dev/null: the tray has nothing to say on a terminal it shares
    // with a server, and inheriting the tty would let it interleave output
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, 1, 2);

    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
#ifdef POSIX_SPAWN_SETSID
    // own session, so SIGINT to the server's foreground process group does
    // not reach the tray — Ctrl-C must stop the server, not the menu bar
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID);
#endif
    pid_t pid;
    posix_spawn(&pid, exe, &fa, &at, argv, environ);
    posix_spawnattr_destroy(&at);
    posix_spawn_file_actions_destroy(&fa);
#endif
}

// GET /health on loopback and read active_requests. Same best-effort shape as
// fetch_served_models: short timeout, and any failure returns 0 so an
// unreachable server reads as "not working" rather than inventing activity.
static int fetch_active_requests(int port) {
    char buf[2048];
    if (!http_get_loopback(port, "/health", buf, sizeof buf)) return 0;
    char *body = strstr(buf, "\r\n\r\n");
    if (!body) return 0;
    jv *v = json_parse(body + 4, strlen(body + 4));
    if (!v) return 0;
    int active = (int)jv_num(jv_get(v, "active_requests"), 0);
    jv_free(v);
    return active;
}

// ------------------------------------------------------------ the glyph
//
// The ensö as pixels, for backends that cannot hand the OS a template image
// (macOS can, and draws the same geometry with NSBezierPath). Coverage
// sampling rather than a GDI or Cairo stroke: sixteen by sixteen samples per
// pixel through an exact inside test for each shape, which is antialiased
// by construction, needs no library, and reads the same on every platform.
// The mark is authored in the macOS drawing's 18-unit y-up box (ring centre
// (9, 9), radius 7, width 1.7, open at the top between 60 and 115 degrees;
// the spark on the 60-degree end; three round-capped streaks), so the two
// backends are one drawing.

static double glyph_dist2(double x, double y, double px, double py) {
    return (x - px) * (x - px) + (y - py) * (y - py);
}

// distance squared from (x,y) to the horizontal segment (x0..x1, sy)
static double glyph_seg_dist2(double x, double y, double x0, double x1, double sy) {
    double cx = x < x0 ? x0 : x > x1 ? x1 : x;
    return glyph_dist2(x, y, cx, sy);
}

typedef struct { double y, x0, x1, w; } glyph_row;

// Weights below the authored ones would vanish in a taskbar: the ring is
// never thinner than 2 px and the spark never smaller than 1.75 px in
// radius, which at 16 and 20 px is the difference between a glyph and a
// thin grey circle with a bump on it. From 24 px up the authored weights
// are the heavier ones and apply unchanged.
static double glyph_ring_w(double px) { double w = 2.0 / px; return w > 1.7 ? w : 1.7; }
static double glyph_spark_r(double px) { double r = 1.75 / px; return r > 1.35 ? r : 1.35; }

static bool glyph_inside(tray_icon_state st, double x, double y,
                         const glyph_row rows[3], double px) {
    const double PI = 3.14159265358979323846;
    const double cx = 9.0, cy = 9.0, r = 7.0, w = glyph_ring_w(px);
    // the ring: |d - r| <= w/2 over the arc from 115 degrees the long way
    // round to 60, plus a round cap at each end
    double dx = x - cx, dy = y - cy;
    double d = sqrt(dx * dx + dy * dy);
    double a = atan2(dy, dx) * 180.0 / PI;          // (-180, 180]
    if (a < 0) a += 360.0;                           // [0, 360)
    bool on_arc = fabs(d - r) <= w / 2 && (a >= 115.0 || a <= 60.0);
    double e0x = cx + r * cos(115.0 * PI / 180.0), e0y = cy + r * sin(115.0 * PI / 180.0);
    double e1x = cx + r * cos(60.0 * PI / 180.0),  e1y = cy + r * sin(60.0 * PI / 180.0);
    if (on_arc || glyph_dist2(x, y, e0x, e0y) <= (w / 2) * (w / 2) ||
        glyph_dist2(x, y, e1x, e1y) <= (w / 2) * (w / 2))
        return true;
    if (st == TRAY_ICON_IDLE) return false;
    // the spark: a dot on the ring's upper-right end
    const double dr = glyph_spark_r(px);
    if (glyph_dist2(x, y, e1x, e1y) <= dr * dr) return true;
    if (st != TRAY_ICON_RUNNING) return false;
    for (int i = 0; i < 3; i++)
        if (glyph_seg_dist2(x, y, rows[i].x0, rows[i].x1, rows[i].y) <=
            (rows[i].w / 2) * (rows[i].w / 2))
            return true;
    return false;
}

// The Runner streaks, hinted to the pixel grid. Authored they are three
// rows 2.07 units apart, 0.95 and 1.2 units wide (the middle one longest);
// at 16 px that is 1.84 px apart and under a pixel wide, and three such
// strokes through coverage sampling are one grey band. So each row's centre
// snaps to a pixel centre and each width to whole pixels (at least one),
// the spacing to whole pixels (at least two), which keeps three crisp lines
// at every size the shell asks for. The ring keeps its exact geometry: an
// arc has no grid to agree with, and 1.5 px antialiased reads as a ring.
static void glyph_rows(int size, glyph_row rows[3]) {
    const double px = size / 18.0;                    // pixels per unit
    static const double x0s[3] = { 9.0 - 4.1, 9.0 - 5.2, 9.0 - 3.8 };
    static const double x1s[3] = { 9.0 + 2.3, 9.0 + 4.0, 9.0 + 1.6 };
    int gap = (int)lround(2.07 * px); if (gap < 2) gap = 2;
    int w_out = (int)lround(0.95 * px); if (w_out < 1) w_out = 1;
    int w_mid = (int)lround(1.2 * px);  if (w_mid < 1) w_mid = 1;
    // the middle row on the pixel centre nearest the mark's centre
    // (device row size/2 for an even size sits on a boundary; the row
    // below it is the centre pixel), in top-down device rows
    double mid_dev = (int)(9.0 * px) + 0.5;
    double dev[3] = { mid_dev - gap, mid_dev, mid_dev + gap };   // top, middle, bottom
    int ws[3] = { w_out, w_mid, w_out };
    for (int i = 0; i < 3; i++) {
        rows[i].y = 18.0 - dev[i] / px;               // back to y-up units
        rows[i].x0 = x0s[i]; rows[i].x1 = x1s[i];
        rows[i].w = ws[i] / px;
    }
}

bool tray_glyph_render(tray_icon_state st, int size, unsigned rgb,
                       unsigned char *bgra) {
    if (!bgra || size < 8 || size > 512) return false;
    enum { SS = 16 };                       // samples per axis per pixel
    const double s = 18.0 / size;           // pixel -> 18-unit box
    const unsigned R = (rgb >> 16) & 255, G = (rgb >> 8) & 255, B = rgb & 255;
    glyph_row rows[3];
    glyph_rows(size, rows);
    for (int row = 0; row < size; row++) {
        for (int col = 0; col < size; col++) {
            int hit = 0;
            for (int j = 0; j < SS; j++) {
                for (int i = 0; i < SS; i++) {
                    double x = (col + (i + 0.5) / SS) * s;
                    double y = 18.0 - (row + (j + 0.5) / SS) * s;   // y-up
                    hit += glyph_inside(st, x, y, rows, 1.0 / s);
                }
            }
            // coverage -> alpha, colour premultiplied by it
            unsigned a = (unsigned)((hit * 255 + (SS * SS) / 2) / (SS * SS));
            unsigned char *px = bgra + ((size_t)row * size + col) * 4;
            px[0] = (unsigned char)((B * a + 127) / 255);
            px[1] = (unsigned char)((G * a + 127) / 255);
            px[2] = (unsigned char)((R * a + 127) / 255);
            px[3] = (unsigned char)a;
        }
    }
    return true;
}

tray_icon_state tray_icon(void) {
    int n = 0;
    instance_rec *r = instances_list(&n);
    bool loaded = false;
    int  active = 0;
    for (int i = 0; i < n; i++) {
        if (strcmp(r[i].mode, "tray") == 0) continue;  // the tray is not a runner
        loaded = true;
        // Only a serving instance can be asked. A `cli` run holds a model too,
        // and counts as loaded, but has no port to answer on.
        if (r[i].port > 0 && active == 0)
            active = fetch_active_requests(r[i].port);
    }
    instances_list_free(r, n);
    if (!loaded) return TRAY_ICON_IDLE;
    return active > 0 ? TRAY_ICON_RUNNING : TRAY_ICON_LOADED;
}

bool tray_should_quit(void) { return g_quit; }

int tray_main(void) {
    cfg_load();

    // headless validation seam: dump the menu the backend would render and
    // exit. Lets CI and the remote Windows box assert menu content without
    // a display; also what the human-click checklist diffs against. Runs
    // BEFORE the single-instance guard — it is read-only, and the checklist
    // diffs it against a tray that is currently up.
    // icon sibling of the same seam: render the three glyph states to files so
    // a design change can be reviewed, and diffed, without a menu bar.
    const char *icon_dir = getenv("XYNTETIK_TRAY_ICON_DUMP");
    if (icon_dir)
        return tray_platform_icon_dump(icon_dir, 144) ? 0 : 1;

    if (getenv("XYNTETIK_TRAY_DUMP")) {
        tray_item items[128];
        int ni2 = tray_menu_build(items, 128);
        int depth = 0;
        for (int i = 0; i < ni2; i++) {
            if (items[i].kind == TRAY_K_SUB_END) { depth--; continue; }
            printf("%*s", depth * 2, "");
            switch (items[i].kind) {
            case TRAY_K_SEP:       printf("---\n"); break;
            case TRAY_K_SUB_BEGIN: depth++; printf(">\n"); break;
            case TRAY_K_CHECK:
                printf("[%c] %s\n", items[i].checked ? 'x' : ' ', items[i].label);
                break;
            case TRAY_K_ACTION:    printf("* %s\n", items[i].label); break;
            default:               printf("  %s\n", items[i].label); break;
            }
        }
        return 0;
    }

    // one tray per machine (R9.5): a lock held for this tray's whole life, so
    // two launches inside a tray's start cannot both start one
    tray_lock_state lock = instances_tray_lock();
    if (lock == TRAY_LOCK_BUSY) {
        fprintf(stderr, "error: another tray controller is running\n");
        return 1;
    }
    // and a live record with mode "tray", for a tray from before the lock
    int ng = 0;
    instance_rec *rg = instances_list(&ng);
    for (int i = 0; i < ng; i++)
        if (strcmp(rg[i].mode, "tray") == 0 && rg[i].pid != (long)getpid()) {
            fprintf(stderr, "error: another tray controller is running (pid %ld)\n",
                    rg[i].pid);
            instances_list_free(rg, ng);
            return 1;
        }
    instances_list_free(rg, ng);

    // A tray that cannot record itself would be invisible to the next launch,
    // which would start another: one resident tray per launch (R9.5).
    if (lock == TRAY_LOCK_UNAVAILABLE || !instances_register("tray", 0, NULL, NULL, 0)) {
        const char *dir = instances_dir();
        fprintf(stderr, "error: this tray cannot record itself in the instance registry (%s), "
                        "so every launch would start another; not starting\n",
                dir ? dir : "no registry directory");
        instances_tray_unlock();
        return 1;
    }
    int rc = tray_platform_run();
    return rc;
}
