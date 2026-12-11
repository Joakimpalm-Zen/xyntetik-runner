// R6.144: a session whose generation the DEVICE cuts short answers 500 device_failed, on a model whose sessions
// still save.
//
// tests/test_inkling2_device_fail.py asserted this over HTTP on Inkling 2's CUDA route until #1083 made that route
// refuse sessions up front (409 session_unsupported: a recurrent model on a device), so the device failure could no
// longer occur under a session there; the 409 half stays in that file. This test pins the 500 half where it still
// happens: a model whose sessions save (test.gguf, attention only; session_unsupported() says NULL for it, and a
// control session below writes its image), the server's own handler (handle_session_start, static in server.c, so
// that TU is #included here as tests/test_tool_attribution.c does it), read back off a socketpair, so the status and
// error code asserted are the ones a caller would see.
//
// The failure is injected the way tests/test_prompt_oom.c injects its allocation failures: session.c is compiled INTO
// this test with model_forward substituted, so the generation's Nth forward fails while the prompt's (engine.c, not
// substituted) runs as it does in the server. The injected forward leaves the state a device that stops answering
// leaves (gpu_disable: the device's KV rows could not be synced back, kv_sync_failed set, no row returned), so
// model_forward_failed() reads it as the device's, as session_run does. No switch is added to the shipped binary.
#include "runner.h"
#include "json.h"
#include "http.h"
#include "server_int.h"
#include "completion.h"
#include "template.h"
#include "api.h"
#include "provenance.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        fprintf(stderr, "ok: %s\n", what);
}

// ------------------------------------------------------ the injected forward

enum { FWD_DEVICE = 1, FWD_HOST = 2 };
static int fwd_calls, fwd_fail_at = -1, fwd_kind;

static float *t_model_forward(model_t *m, int token, int pos) {
    if (fwd_fail_at >= 0 && fwd_calls++ == fwd_fail_at) {
        // FWD_DEVICE: the device stopped answering (gpu_disable's kv_sync_failed); FWD_HOST: a forward that failed
        // for any other reason (no device flag: the allocation's)
        if (fwd_kind == FWD_DEVICE) m->kv_sync_failed = true;
        return NULL;
    }
    return model_forward(m, token, pos);
}

// completion.c's request readers and the work record, stubbed as tests/test_tool_attribution.c stubs them: the
// session routes do not reach them, server.c's other routes do
void run_completion(slot_t *s, sock_t fd, const char *prompt, int api,
                    jv *req, const tool_envelope *env, const render_state *rs) {
    (void)s; (void)fd; (void)prompt; (void)api; (void)req; (void)env; (void)rs;
}
bool absent(const jv *v) { return !v || v->type == J_NULL; }
bool completion_repeat_stats(unsigned long long *hashed, unsigned long long *repeats,
                             unsigned long long *cacheable) {
    *hashed = *repeats = *cacheable = 0;
    return false;
}
bool request_bool(jv *req, const char *key, bool dflt, bool *out) {
    jv *v = jv_get(req, key);
    if (absent(v)) { *out = dflt; return true; }
    if (v->type != J_BOOL) return false;
    *out = v->b;
    return true;
}
bool request_keep_alive(jv *req, bool *present, int *seconds) {
    (void)req; (void)seconds;
    *present = false;
    return true;
}
jv *request_schema(jv *req) { (void)req; return NULL; }
void server_record_work(const work_record *w) { (void)w; }
void server_work_totals(work_totals *out) {
    if (out) memset(out, 0, sizeof(*out));
}

#define model_forward t_model_forward
#include "../src/session.c"
#include "../src/server.c"
#undef model_forward

// ------------------------------------------------------------------ fixture

enum { CTX = 64, BATCH = 4 };

static int  r_status;          // the HTTP status the route answered with, or 0
static char r_body[8192];      // the response, verbatim

// One request body through handle_session_start on slot s; the answer is read back off the socket.
static void run_session(slot_t *s, const char *body) {
    r_status = 0;
    r_body[0] = 0;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) { ck(0, "socketpair"); return; }
    jv *req = json_parse(body, strlen(body));
    if (!req) { ck(0, "parse the request body"); close(sv[0]); close(sv[1]); return; }
    handle_session_start(s, (sock_t)sv[0], req);
    jv_free(req);
    shutdown(sv[0], SHUT_WR);
    size_t got = 0;
    for (;;) {
        ssize_t r = recv(sv[1], r_body + got, sizeof(r_body) - 1 - got, 0);
        if (r <= 0) break;
        got += (size_t)r;
        if (got >= sizeof(r_body) - 1) break;
    }
    r_body[got] = 0;
    close(sv[0]);
    close(sv[1]);
    if (!strncmp(r_body, "HTTP/1.1 ", 9)) r_status = atoi(r_body + 9);
}

// The files in dir whose names end in suffix.
static int count_files(const char *dir, const char *suffix) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    int n = 0;
    size_t ls = strlen(suffix);
    for (struct dirent *de; (de = readdir(d));) {
        size_t l = strlen(de->d_name);
        if (l >= ls && !strcmp(de->d_name + l - ls, suffix)) n++;
    }
    closedir(d);
    return n;
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    char dir[] = "/tmp/test-session-device-fail-XXXXXX";
    if (!mkdtemp(dir)) { fprintf(stderr, "FAIL: mkdtemp\n"); return 1; }
    char sdir[sizeof dir + 16];
    snprintf(sdir, sizeof sdir, "%s/s", dir);

    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode = GPU_OFF;
    p.n_threads = 1;
    p.n_ctx = CTX;
    p.n_batch = BATCH;
    slot_t s;
    memset(&s, 0, sizeof s);
    tokenizer tok;
    memset(&tok, 0, sizeof tok);
    s.m = calloc(1, sizeof(*s.m));
    bool up = s.m && model_load(s.m, "test.gguf", &p) && tokenizer_init(&tok, &s.m->gf);
    s.tok = &tok;
    s.smp_base.temp = 0;
    s.smp_base.repeat_penalty = 1.0f;
    s.smp_base.rng = 1;
    s.smp = s.smp_base;
    up = up && engine_init(&s.e, s.m, &tok, &s.smp);
    // the image's provenance (the binary's and the model's digests), and the --sessions directory, as the server sets
    // them up at its start
    provenance_init();
    provenance_load pl;
    memset(&pl, 0, sizeof pl);
    pl.model_path = "test.gguf";
    if (up) provenance_note_load(&pl);
    up = up && sessions_configure(sdir);
    ck(up, "load test.gguf on the host and configure --sessions");
    if (!up) return 1;
    s.e.ignore_eos = true;
    SV.ignore_eos = true;

    // 0. this model's sessions save: the server's own predicate, and a control that suspends and writes its image
    ck(session_unsupported(s.m) == NULL, "test.gguf's sessions are supported (session_unsupported: NULL)");
    run_session(&s, "{\"prompt\":\"hello there, general\",\"max_tokens\":6,\"suspend_after\":2,\"temperature\":0,"
                    "\"ignore_eos\":true}");
    ck(r_status == 200 && strstr(r_body, "\"finish_reason\":\"suspended\"") && !strstr(r_body, "\"id\":null"),
       "control: a suspended session answers 200 with its image's id");
    ck(count_files(sdir, ".session") == 1, "control: its image is in --sessions");
    if (r_status != 200) fprintf(stderr, "  the control's answer: %.400s\n", r_body);

    // 1. the device cuts the generation: the second generated token's forward fails as a device that stops answering
    fwd_calls = 0;
    fwd_fail_at = 1;
    fwd_kind = FWD_DEVICE;
    run_session(&s, "{\"prompt\":\"hello there, general\",\"max_tokens\":6,\"temperature\":0,\"ignore_eos\":true}");
    ck(fwd_calls > fwd_fail_at, "device cut: the generation reached the failing forward (the prompt's ran as served)");
    ck(r_status == 500, "device cut: the session answers 500");
    ck(strstr(r_body, "\"code\":\"device_failed\"") != NULL, "device cut: its error code is device_failed");
    ck(strstr(r_body, "on the device") != NULL && strstr(r_body, "out of memory") == NULL,
       "device cut: the message names the device, not memory");
    if (r_status != 500) fprintf(stderr, "  the device cut's answer: %.400s\n", r_body);
    ck(count_files(sdir, ".session") == 1 && count_files(sdir, ".partial") == 0,
       "device cut: no image written, none left half-written");

    // 2. the contrast: the same forward failing with no device flag is the allocation's, 500 out_of_memory
    s.m->kv_sync_failed = false;   // the test's own reset: a real device failure ends the instance
    fwd_calls = 0;
    fwd_fail_at = 1;
    fwd_kind = FWD_HOST;
    run_session(&s, "{\"prompt\":\"hello there, general\",\"max_tokens\":6,\"temperature\":0,\"ignore_eos\":true}");
    ck(r_status == 500 && strstr(r_body, "\"code\":\"out_of_memory\"") != NULL,
       "host failure: the same cut without the device flag answers 500 out_of_memory");
    fwd_fail_at = -1;

    model_free(s.m);
    free(s.m);
    tokenizer_free(&tok);
    char cmd[sizeof dir + 16];
    snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
    if (system(cmd) != 0) fprintf(stderr, "note: could not remove %s\n", dir);
    fprintf(stderr, "%s\n", g_fail ? "test-session-device-fail: FAIL" : "test-session-device-fail: PASS");
    return g_fail;
}
