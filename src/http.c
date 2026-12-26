// HTTP transport and framing. Lifted out of server.c (RNR-019); see http.h.
#include "http.h"
#include "compat.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __linux__
#include <netinet/tcp.h>
#endif

#ifdef _WIN32
void sock_init(void) {
    WSADATA w;
    WSAStartup(MAKEWORD(2, 2), &w);
}
int  sock_recv(sock_t fd, char *buf, size_t n) { return recv(fd, buf, (int)n, 0); }
int  sock_send(sock_t fd, const char *buf, size_t n) { return send(fd, buf, (int)n, 0); }
int  sock_peek(sock_t fd, char *buf, size_t n) { return recv(fd, buf, (int)n, MSG_PEEK); }
bool sock_peer_closed(sock_t fd) {
    // Winsock has no MSG_DONTWAIT. A zero-timeout readiness check makes the
    // following peek non-blocking; this is the same shape accept_fastpath uses
    // before its own MSG_PEEK. No other thread reads an in-flight request fd.
    fd_set rs;
    struct timeval tv = {0, 0};
    FD_ZERO(&rs);
    FD_SET(fd, &rs);
    if (select(0, &rs, NULL, NULL, &tv) != 1) return false;
    char byte;
    return recv(fd, &byte, 1, MSG_PEEK) == 0;
}
void sock_close(sock_t fd) { closesocket(fd); }
#define SOCK_SHUT_WR SD_SEND
bool sock_timed_out(void) { return WSAGetLastError() == WSAETIMEDOUT; }
// Winsock reports through WSAGetLastError, NOT errno — strerror(errno) here
// prints "Success" (or a stale unrelated error) for a genuine bind failure,
// which is worse than no reason at all. FormatMessage gives the real text.
const char *sock_errstr(void) {
    static char buf[768];   // 255 UTF-16 units are at most 765 bytes of UTF-8
    DWORD e = (DWORD)WSAGetLastError();
    // wide, then UTF-8: the system's text is localized, and the narrow call
    // gives it in the ANSI code page inside output that is UTF-8
    wchar_t wbuf[256];
    DWORD wn = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM |
                              FORMAT_MESSAGE_IGNORE_INSERTS, NULL, e,
                              MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
                              wbuf, sizeof wbuf / sizeof *wbuf - 1, NULL);
    while (wn > 0 && (wbuf[wn - 1] == L'\n' || wbuf[wn - 1] == L'\r')) wbuf[--wn] = 0;
    int n = wn ? WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wn, buf, (int)sizeof buf - 1,
                                     NULL, NULL) : 0;
    buf[n > 0 ? n : 0] = 0;
    if (n <= 0) snprintf(buf, sizeof(buf), "winsock error %lu", (unsigned long)e);
    return buf;
}
void sock_recv_timeout(sock_t fd, double s) {
    DWORD ms = (DWORD)(s * 1000.0);
    if (ms == 0) ms = 1; // 0 would mean "block forever" on winsock
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms, sizeof(ms));
}
void sock_send_timeout(sock_t fd, double s) {
#ifdef RUNNER_TEST_NO_WRITE_TIMEOUT
    (void)fd; (void)s;
#else
    DWORD ms = (DWORD)(s * 1000.0);
    if (ms == 0) ms = 1;
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&ms, sizeof(ms));
#endif
}
#else
void sock_init(void) {
#ifndef RUNNER_TEST_SIGPIPE_DEFAULT
    signal(SIGPIPE, SIG_IGN);
#endif
}
int  sock_recv(sock_t fd, char *buf, size_t n) { return (int)read(fd, buf, n); }
int  sock_send(sock_t fd, const char *buf, size_t n) { return (int)write(fd, buf, n); }
int  sock_peek(sock_t fd, char *buf, size_t n) { return (int)recv(fd, buf, n, MSG_PEEK); }
bool sock_peer_closed(sock_t fd) {
    char byte;
    // Only an orderly FIN is cancellation. Positive means data (possibly the
    // next pipelined request) and is left untouched by MSG_PEEK. Negative —
    // especially EAGAIN/EWOULDBLOCK for an alive, quiet peer — is not proof.
    return recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
}
void sock_close(sock_t fd) { close(fd); }
#define SOCK_SHUT_WR SHUT_WR
bool sock_timed_out(void) { return errno == EAGAIN || errno == EWOULDBLOCK; }
const char *sock_errstr(void) { return strerror(errno); }
void sock_recv_timeout(sock_t fd, double s) {
    struct timeval tv;
    tv.tv_sec = (time_t)s;
    tv.tv_usec = (suseconds_t)((s - (double)tv.tv_sec) * 1e6);
    if (tv.tv_sec == 0 && tv.tv_usec == 0) tv.tv_usec = 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}
void sock_send_timeout(sock_t fd, double s) {
#ifdef RUNNER_TEST_NO_WRITE_TIMEOUT
    (void)fd; (void)s;
#else
    struct timeval tv;
    tv.tv_sec = (time_t)s;
    tv.tv_usec = (suseconds_t)((s - (double)tv.tv_sec) * 1e6);
    if (tv.tv_sec == 0 && tv.tv_usec == 0) tv.tv_usec = 1000;
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef __linux__
    // SO_SNDTIMEO bounds one blocking write, but Linux can keep a zero-window
    // connection alive indefinitely through probes / tiny partial progress.
    // TCP_USER_TIMEOUT gives the same 30 s policy to data stranded by a peer
    // that advertises no receive window, which is the real dead-reader stall.
    unsigned int ms = (unsigned int)(s * 1000.0);
    if (ms == 0) ms = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &ms, sizeof(ms));
#endif
#endif
}
#endif

// case-insensitive prefix compare (strncasecmp is not universal)
static int ci_ncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int ca = a[i] >= 'A' && a[i] <= 'Z' ? a[i] + 32 : (unsigned char)a[i];
        int cb = b[i] >= 'A' && b[i] <= 'Z' ? b[i] + 32 : (unsigned char)b[i];
        if (ca != cb) return ca - cb;
        if (ca == 0) return 0;
    }
    return 0;
}

static bool local_authority(const char *s, size_t n) {
    while (n && (*s == ' ' || *s == '\t')) { s++; n--; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t')) n--;
    size_t host_n;
    const char *port = NULL;
    if (n && s[0] == '[') {
        const char *close = memchr(s, ']', n);
        if (!close) return false;
        host_n = (size_t)(close - s + 1);
        if (host_n < n) {
            if (s[host_n] != ':') return false;
            port = s + host_n + 1;
        }
    } else {
        const char *colon = memchr(s, ':', n);
        host_n = colon ? (size_t)(colon - s) : n;
        if (colon) port = colon + 1;
    }
    bool local = (host_n == 9 && ci_ncmp(s, "localhost", 9) == 0) ||
                 (host_n == 9 && memcmp(s, "127.0.0.1", 9) == 0) ||
                 (host_n == 5 && memcmp(s, "[::1]", 5) == 0);
    if (!local) return false;
    if (!port) return true;
    size_t port_n = n - (size_t)(port - s);
    if (!port_n || port_n > 5) return false;
    unsigned value = 0;
    for (size_t i = 0; i < port_n; i++) {
        if (port[i] < '0' || port[i] > '9') return false;
        value = value * 10 + (unsigned)(port[i] - '0');
    }
    return value >= 1 && value <= 65535;
}

bool validate_request_authority(char *first_header, char *header_end) {
    int hosts = 0, origins = 0;
    for (char *line = first_header; line < header_end;) {
        char *end = strstr(line, "\r\n");
        if (!end || end > header_end) return false;
        char *colon = memchr(line, ':', (size_t)(end - line));
        if (colon) {
            size_t name_n = (size_t)(colon - line);
            const char *value = colon + 1;
            size_t value_n = (size_t)(end - value);
            if (name_n == 4 && ci_ncmp(line, "Host", 4) == 0) {
                if (++hosts != 1 || !local_authority(value, value_n)) return false;
            } else if (name_n == 6 && ci_ncmp(line, "Origin", 6) == 0) {
                if (++origins != 1) return false;
                while (value_n && (*value == ' ' || *value == '\t')) {
                    value++; value_n--;
                }
                while (value_n && (value[value_n - 1] == ' ' ||
                                   value[value_n - 1] == '\t')) value_n--;
                size_t scheme_n = value_n >= 7 && ci_ncmp(value, "http://", 7) == 0
                                  ? 7 : value_n >= 8 &&
                                    ci_ncmp(value, "https://", 8) == 0 ? 8 : 0;
                if (!scheme_n || !local_authority(value + scheme_n,
                                                   value_n - scheme_n))
                    return false;
            }
        }
        line = end + 2;
    }
    return hosts == 1;
}

bool request_id_valid(const char *s, size_t n) {
    if (n < 1 || n > 64) return false;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '.' || c == '_' || c == ':' || c == '-'))
            return false;
    }
    return true;
}

int request_header_id(char *first_header, char *header_end, const char *name,
                      char out[65]) {
    size_t want = strlen(name);
    int found = 0;
    out[0] = 0;
    for (char *line = first_header; line < header_end;) {
        char *end = strstr(line, "\r\n");
        if (!end || end > header_end) end = header_end;
        char *colon = memchr(line, ':', (size_t)(end - line));
        if (colon && (size_t)(colon - line) == want && ci_ncmp(line, name, want) == 0) {
            const char *v = colon + 1;
            size_t n = (size_t)(end - v);
            while (n && (*v == ' ' || *v == '\t')) { v++; n--; }
            while (n && (v[n - 1] == ' ' || v[n - 1] == '\t')) n--;
            if (found || !request_id_valid(v, n)) return -1;
            memcpy(out, v, n);
            out[n] = 0;
            found = 1;
        }
        line = end + 2;
    }
    return found;
}

// Parse the two HTTP fields that determine request framing. Header names are
// compared as complete, line-anchored fields: text inside another field's
// value must never influence framing. Runner does not implement transfer
// codings, and multiple Content-Length fields are rejected even when equal so
// every accepted request has one unambiguous interpretation.
bool parse_request_framing(char *first_header, char *header_end,
                                  size_t *content_length) {
    bool saw_length = false;
    *content_length = 0;
    for (char *line = first_header; line < header_end;) {
        char *end = strstr(line, "\r\n");
        if (!end || end > header_end) return false;
        char *colon = memchr(line, ':', (size_t)(end - line));
        if (colon) {
            size_t name_n = (size_t)(colon - line);
            bool is_length = name_n == 14 &&
                             ci_ncmp(line, "Content-Length", 14) == 0;
            bool is_transfer = name_n == 17 &&
                               ci_ncmp(line, "Transfer-Encoding", 17) == 0;
            if (is_transfer) return false;
            if (is_length) {
                if (saw_length) return false;
                saw_length = true;
                char *p = colon + 1;
                while (p < end && (*p == ' ' || *p == '\t')) p++;
                char *digits = p;
                size_t value = 0;
                while (p < end && *p >= '0' && *p <= '9') {
                    size_t digit = (size_t)(*p - '0');
                    if (value > ((size_t)-1 - digit) / 10) return false;
                    value = value * 10 + digit;
                    p++;
                }
                if (p == digits) return false;
                while (p < end && (*p == ' ' || *p == '\t')) p++;
                if (p != end) return false;
                *content_length = value;
            }
        }
        line = end + 2;
    }
    return true;
}

bool parse_request_line(char *hdr, char method[8], char path[256],
                               char **first_header) {
    char *end = strstr(hdr, "\r\n");
    if (!end) return false;
    *end = 0;
    char *sp1 = strchr(hdr, ' ');
    char *sp2 = sp1 ? strchr(sp1 + 1, ' ') : NULL;
    bool shape = sp1 && sp1 != hdr && sp2 && sp2 != sp1 + 1 &&
                 sp2[1] != 0 && strchr(sp2 + 1, ' ') == NULL;
    size_t method_n = shape ? (size_t)(sp1 - hdr) : 0;
    size_t path_n = shape ? (size_t)(sp2 - sp1 - 1) : 0;
    bool valid = shape && method_n < 8 && path_n < 256 &&
                 (!strcmp(sp2 + 1, "HTTP/1.1") ||
                  !strcmp(sp2 + 1, "HTTP/1.0"));
    if (valid) {
        memcpy(method, hdr, method_n);
        method[method_n] = 0;
        memcpy(path, sp1 + 1, path_n);
        path[path_n] = 0;
    }
    *end = '\r';
    *first_header = end + 2;
    return valid;
}

// ---------------------------------------------------------------- helpers

#ifdef RUNNER_TEST_TURN_GUARD
_Thread_local int sock_write_forbidden;
#endif

bool send_all(sock_t fd, const char *s, size_t n) {
#ifdef RUNNER_TEST_TURN_GUARD
    // The rule this build exists to enforce: a blocking client write under the
    // device turn stops every other slot for as long as the client likes.
    if (sock_write_forbidden) {
        fprintf(stderr, "turn-guard: blocking client write under the device turn\n");
        fflush(stderr);
        _exit(86);
    }
#endif
    while (n > 0) {
        int w = sock_send(fd, s, n);
        if (w <= 0) return false;
        s += w;
        n -= (size_t)w;
    }
    return true;
}

int sock_send_nb(sock_t fd, const char *buf, size_t n) {
#ifdef _WIN32
    // Winsock has no MSG_DONTWAIT, and a readiness check then a blocking send
    // is not the same thing: the send can still wait for room.
    u_long on = 1, off = 0;
    if (ioctlsocket(fd, FIONBIO, &on) != 0) return -1;
    int w = send(fd, buf, (int)n, 0);
    int err = w < 0 ? WSAGetLastError() : 0;
    ioctlsocket(fd, FIONBIO, &off);
    if (w >= 0) return w;
    return err == WSAEWOULDBLOCK ? 0 : -1;
#else
    // O_NONBLOCK and not MSG_DONTWAIT: with a full send buffer macOS keeps a
    // MSG_DONTWAIT send waiting for the socket's whole SO_SNDTIMEO, 30 s here,
    // and for ever on a socket with none (R3.36). The flag is on the open file,
    // which only this request's thread writes to.
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) return -1;
    int w = (int)send(fd, buf, n, 0);
    int err = errno;
    fcntl(fd, F_SETFL, flags);
    if (w >= 0) return w;
    return err == EAGAIN || err == EWOULDBLOCK || err == EINTR ? 0 : -1;
#endif
}

void stream_out_init(stream_out *o, size_t cap) {
    memset(o, 0, sizeof *o);
    o->cap = cap;
}

size_t stream_out_pending(const stream_out *o) { return o->tail - o->head; }

void stream_out_block_for_test(stream_out *o, bool blocked) { o->blocked = blocked; }

void stream_out_free(stream_out *o) {
    free(o->buf);
    o->buf = NULL;
    o->head = o->tail = o->alloc = 0;
}

int stream_out_write(stream_out *o, sock_t fd, const char *s, size_t n) {
    // the queue first, so a later write cannot overtake it
    while (!o->blocked && o->tail > o->head) {
        int w = sock_send_nb(fd, o->buf + o->head, o->tail - o->head);
        if (w < 0) return STREAM_OUT_GONE;
        if (w == 0) break;
        o->head += (size_t)w;
    }
    if (o->head == o->tail) o->head = o->tail = 0;
    while (!o->blocked && o->tail == 0 && n > 0) {
        int w = sock_send_nb(fd, s, n);
        if (w < 0) return STREAM_OUT_GONE;
        if (w == 0) break;
        s += w;
        n -= (size_t)w;
    }
    if (n == 0) return STREAM_OUT_OK;
    size_t queued = o->tail - o->head;
    if (n > o->cap - queued) return STREAM_OUT_FULL;
    if (o->tail + n > o->alloc && o->head > 0) {
        memmove(o->buf, o->buf + o->head, queued);
        o->head = 0;
        o->tail = queued;
    }
    if (o->tail + n > o->alloc) {
        size_t want = o->alloc ? o->alloc * 2 : 64 * 1024;
        if (want < queued + n) want = queued + n;
        if (want > o->cap) want = o->cap;
        char *b = realloc(o->buf, want);
        if (!b) return STREAM_OUT_FULL;
        o->buf = b;
        o->alloc = want;
    }
    memcpy(o->buf + o->tail, s, n);
    o->tail += n;
    return STREAM_OUT_OK;
}

bool stream_out_drain(stream_out *o, sock_t fd) {
    size_t n = o->tail - o->head;
    bool ok = n == 0 || send_all(fd, o->buf + o->head, n);
    o->head = o->tail = 0;
    return ok;
}

const char *reason_phrase(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Internal Server Error";
    }
}

// Close a connection whose request may still be unread, after the reply has
// been written: a refusal from the accept thread (queue full, shutting down)
// never reads the request, and some slot refusals answer before the body.
// Closing with unread bytes in the receive buffer sends RST instead of FIN,
// and a Windows client's stack then discards the reply it has not read yet:
// the conformance run on the hosted Windows runner saw WinError 10054 with
// no bytes where the 503 should have been (2026-10-13). So: half-close the
// write side (the client sees EOF right after the reply), drain what the
// client sent, bounded in bytes and time, then close. A client that has
// already read the reply and closed makes the drain return at once.
void sock_close_drained(sock_t fd) {
    shutdown(fd, SOCK_SHUT_WR);
    sock_recv_timeout(fd, 0.05);
    char sink[4096];
    size_t total = 0;
    while (total < (size_t)1 << 20) {
        int r = sock_recv(fd, sink, sizeof sink);
        if (r <= 0) break;
        total += (size_t)r;
    }
    sock_close(fd);
}

void send_response(sock_t fd, int code, const char *ctype, const char *body,
                          size_t blen) {
    char hdr[256];
    const char *msg = reason_phrase(code);
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                      code, msg, ctype, blen);
    if (send_all(fd, hdr, hn)) send_all(fd, body, blen);
}

// Send a built JSON body, or 500 if the builder ran out of memory. A short
// body that still parses as success is worse than an error: the client cannot
// tell anything went wrong.
void send_error(sock_t fd, int code, const char *message);
void send_error_detail(sock_t fd, int code, const char *message,
                              const char *param, const char *error_code);

void send_built(sock_t fd, sbuf *b) {
    if (b->failed) send_error(fd, 500, "out of memory building response");
    else send_response(fd, 200, "application/json", b->s, b->n);
}

void send_error(sock_t fd, int code, const char *message) {
    send_error_detail(fd, code, message, NULL, NULL);
}

// The body is built whole (R4.48.25.1): it was escaped into fixed buffers (384 bytes for the message, 128 for the
// param and the code), so a longer refusal lost its end without a word and the client read half a sentence as the
// whole reason (tests/test_send_error.c). If the builder runs out of memory, a fixed body says so at the same code.
void send_error_detail(sock_t fd, int code, const char *message,
                              const char *param, const char *error_code) {
    if (fd == SOCK_INVALID) return;
    sbuf b = {0};
    sb_lit(&b, "{\"error\":{\"message\":\"");
    sb_esc(&b, message, strlen(message));
    sb_lit(&b, "\",\"type\":\"");
    sb_lit(&b, code >= 500 ? "server_error" : "invalid_request_error");
    sb_lit(&b, "\",\"param\":");
    if (param) { sb_lit(&b, "\""); sb_esc(&b, param, strlen(param)); sb_lit(&b, "\""); }
    else sb_lit(&b, "null");
    sb_lit(&b, ",\"code\":");
    if (error_code) { sb_lit(&b, "\""); sb_esc(&b, error_code, strlen(error_code)); sb_lit(&b, "\""); }
    else sb_lit(&b, "null");
    sb_lit(&b, "}}");
    if (b.failed) {
        static const char oom[] = "{\"error\":{\"message\":\"out of memory building the error response\","
                                  "\"type\":\"server_error\",\"param\":null,\"code\":null}}";
        send_response(fd, code, "application/json", oom, sizeof oom - 1);
    } else {
        send_response(fd, code, "application/json", b.s, b.n);
    }
    free(b.s);
}
