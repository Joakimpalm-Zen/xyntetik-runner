// Persistent and forkable KV prefixes (Phase 7).
//
// The feature's whole value is skipping prefill; its whole risk is that a
// forked prefix does not actually correspond to the prompt it was installed
// for, in which case generation is silently conditioned on somebody else's
// context and nothing anywhere reports an error. So the gate here is
// *identity*, not speed:
//
//   a sequence that forks a cached prefix must produce, bit for bit, the
//   logits it would have produced by prefilling the whole prompt itself.
//
// Everything else in this file exists to make that claim hard to pass by
// accident: the fork happens on a *different* model instance than the one that
// stored it, one fork is partial (fewer tokens than were stored), and the
// negative cases check that a snapshot from an incompatible context length or
// KV type is refused rather than reinterpreted.
//
// The first test is not about the cache at all. It pins the invariant the
// cache is built on: e->hist always describes the tokens whose KV really
// occupies [0, e->pos). engine_rewind and the prefix cache both trust that,
// and it used to be false on the context-overflow path.
#include "runner.h"
#include "compat.h"

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *g_path = "test.gguf";
static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        fprintf(stderr, "ok: %s\n", what);
}

enum { CTX = 96, BATCH_MAX = 64 };
static int g_batch = 4;   // the prefill chunk; make test runs 4 and 64

// A reused (forked or rewound) prefix's logits against a cold prefill's.
// Bit-identity holds only where the two runs put each row in a chunk of the
// same geometry, on any backend: a row's arithmetic can depend on its chunk's
// width (the CPU's batched dots on some hosts, MANUAL --record; on Metal the
// GEMM tiles from 4 rows, the identity matvec under that). So the CPU at
// chunk 4, this fixture's geometry, is held bitwise, and every other run
// (chunk 64 on any backend, a device at any chunk) within a bound: mean
// |dlogit| as a fraction of the logit range, PREFIX_LIMIT (else GPU_ID_LIMIT,
// else 2e-3). make test sets each backend's measured one. Until 2026-10-31
// this test ran at chunk 4 only, which hid that bitwise reuse did not hold
// at real chunk sizes on Metal, x86 or arm64 (R3.25).
static void ck_logits(const model_t *m, const float *got, const float *want, const char *what) {
    const bool bitwise = !m->gpu && g_batch == 4;
    if (!got || !want) { ck(0, what); return; }
    int n = m->n_vocab, diffs = 0;
    double dev = 0, lo = want[0], hi = want[0];
    for (int i = 0; i < n; i++) {
        if (got[i] != want[i]) diffs++;
        dev += fabs((double)got[i] - want[i]);
        if (want[i] < lo) lo = want[i];
        if (want[i] > hi) hi = want[i];
    }
    if (bitwise) { ck(diffs == 0, what); return; }
    const char *e = getenv("PREFIX_LIMIT");
    if (!e || !*e) e = getenv("GPU_ID_LIMIT");
    double limit = e && *e ? strtod(e, NULL) : 2e-3;
    double frac = hi > lo ? dev / n / (hi - lo) : 1e9;
    char line[256];
    snprintf(line, sizeof line, "%s (%s, chunk %d: %d differ, %.3g of range, limit %g)",
             what, m->gpu ? "device" : "cpu", g_batch, diffs, frac, limit);
    ck(frac <= limit, line);
}

static model_params base_params(void) {
    model_params p;
    memset(&p, 0, sizeof(p));
    // TEST_PREFIX_CPU=1 holds the CPU path on a GPU build (the residue
    // measurement for the chunk-64 bound)
    p.gpu_mode  = getenv("TEST_PREFIX_CPU") ? GPU_OFF : GPU_AUTO;
    p.n_threads = 1;
    p.n_ctx     = CTX;
    p.n_batch   = g_batch;
    return p;
}

// A loaded model plus the tokenizer/sampler/engine a server slot wraps it in.
typedef struct { model_t m; tokenizer tok; sampler smp; engine e; } slot;

static bool slot_open(slot *s, const model_params *p) {
    memset(s, 0, sizeof(*s));
    if (!model_load(&s->m, g_path, p)) return false;
    if (!tokenizer_init(&s->tok, &s->m.gf)) { model_free(&s->m); return false; }
    s->smp.temp = 0;              // greedy; logits are compared directly anyway
    s->smp.repeat_penalty = 1.0f;
    s->smp.rng = 1;
    engine_init(&s->e, &s->m, &s->tok, &s->smp);
    return true;
}

static void slot_close(slot *s) {
    free(s->e.hist);
    tokenizer_free(&s->tok);
    model_free(&s->m);
}

// deterministic pseudo-token stream inside the model's vocabulary
static void fill_tokens(int32_t *t, int n, int vocab, uint32_t seed) {
    for (int i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        t[i] = (int32_t)(seed % (uint32_t)(vocab > 2 ? vocab - 1 : 1)) + 1;
    }
}

// --------------------------------------------------------------- hist coherence
//
// engine_feed used to write the whole token run into e->hist up front and only
// if the run fit the context, then feed it batch by batch. A run that did NOT
// fit therefore skipped the write entirely while the loop still advanced
// e->pos by every batch that did fit, leaving hist describing the *previous*
// request over KV rows belonging to this one. engine_rewind then handed the
// next request a "matching" prefix that matched nothing, which is exactly the
// silent-conditioning failure the prefix cache must never have.
static void test_hist_tracks_kv_on_overflow(void) {
    slot s;
    model_params p = base_params();
    if (!slot_open(&s, &p)) { ck(0, "load model"); return; }

    int32_t a[CTX], b[CTX + BATCH_MAX * 3];
    fill_tokens(a, CTX, s.m.n_vocab, 1);
    fill_tokens(b, CTX + g_batch * 3, s.m.n_vocab, 2);

    engine_reset(&s.e);
    ck(engine_feed(&s.e, a, CTX) != NULL, "a full-context feed succeeds");
    ck(s.e.pos == CTX, "pos is at the context end");

    // now a run that cannot fit: some of it is fed, then the feed fails
    engine_reset(&s.e);
    ck(engine_feed(&s.e, b, CTX + g_batch * 3) == NULL, "an oversized feed fails");
    ck(s.e.pos > 0, "the batches that fitted were still fed");

    bool coherent = true;
    for (int i = 0; i < s.e.pos; i++)
        if (s.e.hist[i] != b[i]) coherent = false;
    ck(coherent, "hist describes the tokens whose KV is really in [0, pos)");

    slot_close(&s);
}

// --------------------------------------------------------- the abandoned step
//
// engine_gen_step hands the caller a token and the KV row its forward will
// occupy, and counts that row as occupied the moment it does. A caller that
// abandons the loop instead of forwarding -- sched_generate does, on a request
// deadline, a failed microbatch, or shutdown -- would otherwise leave e->pos
// covering a row nothing ever wrote, over a hist entry naming the token it
// would have held. That is the same lie the overflow path above used to tell,
// and the next request's rewind believes it: it "keeps" the phantom row and
// decodes against KV nobody computed.
static void test_abandoned_step_drops_its_row(void) {
    model_params p = base_params();
    slot warm, cold;
    if (!slot_open(&warm, &p) || !slot_open(&cold, &p)) {
        ck(0, "load two instances for the abandoned step");
        return;
    }

    // N is a multiple of the default chunk (4) so the continuation's last chunk covers the same
    // positions in both instances: this is a KV claim, not a batch-shape one.
    enum { N = 20 };
    int32_t prompt[N + 2];
    fill_tokens(prompt, N, warm.m.n_vocab, 31);

    engine_reset(&warm.e);
    float *lg = engine_feed(&warm.e, prompt, N);
    ck(lg != NULL, "prefill before the abandoned step");

    engine_gen_begin(&warm.e, 8);
    int32_t tok = 0;
    int pos = 0;
    ck(engine_gen_step(&warm.e, lg, NULL, NULL, &tok, &pos) == ENGINE_STEP_MORE,
       "the first step asks for a forward");
    // the caller's deadline expires here; that forward is never issued
    engine_gen_end(&warm.e, NULL, NULL, NULL);
    ck(warm.e.pos == N, "an abandoned step gives its KV row back");

    // the observable consequence: the session's next request replays the token
    // that was delivered, and a rewind that kept the phantom row decodes
    // against KV nobody computed
    prompt[N] = tok;
    fill_tokens(prompt + N + 1, 1, warm.m.n_vocab, 41);
    int keep = engine_rewind(&warm.e, prompt, N + 2);
    float *wl = engine_feed(&warm.e, prompt + keep, N + 2 - keep);
    engine_reset(&cold.e);
    float *cl = engine_feed(&cold.e, prompt, N + 2);
    ck_logits(&warm.m, wl, cl, "a rewind after an abandoned step matches a cold prefill");

    slot_close(&warm);
    slot_close(&cold);
}

// ------------------------------------------------------------------ the gate
//
// Store a prefix from one model instance, fork it into another, and require
// the forked instance's logits to be bit-identical to a cold full prefill.
static void test_fork_is_bit_identical(void) {
    model_params p = base_params();
    slot warm, cold, forked;
    if (!slot_open(&warm, &p) || !slot_open(&cold, &p) || !slot_open(&forked, &p)) {
        ck(0, "load three instances");
        return;
    }
    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, 3600);

    enum { SHARED = 48, TAIL = 11 };
    int32_t prompt[SHARED + TAIL];
    fill_tokens(prompt, SHARED + TAIL, warm.m.n_vocab, 7);

    // 1. the warm instance prefills the shared block and publishes it
    engine_reset(&warm.e);
    double t0 = now_s();
    ck(engine_feed(&warm.e, prompt, SHARED) != NULL, "warm prefill");
    engine_prefix_publish(&warm.e, prompt, SHARED, SHARED, now_s() - t0);

    prefix_cache_stats st;
    prefix_cache_stats_get(&st);
    ck(st.entries == 1, "the published prefix is resident");
    ck(st.bytes > 0, "the cache reports its snapshot bytes");

    // 2. the cold instance prefills the whole prompt with no reuse at all
    engine_reset(&cold.e);
    float *cold_logits = engine_feed(&cold.e, prompt, SHARED + TAIL);
    ck(cold_logits != NULL, "cold prefill");
    float *ref = malloc(sizeof(float) * (size_t)cold.m.n_vocab);
    memcpy(ref, cold_logits, sizeof(float) * (size_t)cold.m.n_vocab);

    // 3. a third, never-used instance forks the cached prefix and feeds only
    //    the tail: different model_t, different KV cache, and it never saw a
    //    single one of the shared tokens.
    prefix_reuse r = engine_prefix_reuse(&forked.e, prompt, SHARED + TAIL);
    ck(r.forked == SHARED, "the whole stored prefix is forked into a cold slot");
    ck(r.keep == SHARED, "prefill starts after the forked prefix");
    float *fl = engine_feed(&forked.e, prompt + r.keep, SHARED + TAIL - r.keep);
    ck(fl != NULL, "the forked instance feeds the remaining tail");

    ck_logits(&forked.m, fl, ref, "forked logits match a cold full prefill");

    // hist must describe the forked rows too, or the next request's rewind is
    // back to trusting a lie
    bool coherent = true;
    for (int i = 0; i < SHARED + TAIL; i++)
        if (forked.e.hist[i] != prompt[i]) coherent = false;
    ck(coherent, "a forked prefix leaves hist describing the forked tokens");

    // 4. a PARTIAL fork: a prompt that diverges inside the stored run must
    //    install only the leading tokens that really match.
    enum { DIVERGE_AT = SHARED - 9 };
    int32_t other[SHARED + TAIL];
    memcpy(other, prompt, sizeof(other));
    other[DIVERGE_AT] = other[DIVERGE_AT] % (warm.m.n_vocab - 2) + 1;
    if (other[DIVERGE_AT] == prompt[DIVERGE_AT]) other[DIVERGE_AT] += 1;

    slot part, cold2;
    if (slot_open(&part, &p) && slot_open(&cold2, &p)) {
        prefix_reuse pr = engine_prefix_reuse(&part.e, other, SHARED + TAIL);
        ck(pr.forked == DIVERGE_AT,
           "a partial match forks exactly the tokens that match");
        float *pl = engine_feed(&part.e, other + pr.keep,
                                SHARED + TAIL - pr.keep);
        float *c2 = engine_feed(&cold2.e, other, SHARED + TAIL);
        ck_logits(&part.m, pl, c2, "a partially forked prefix still matches a cold prefill");
        slot_close(&cold2);
        slot_close(&part);
    }

    prefix_cache_stats_get(&st);
    ck(st.hits >= 2 && st.tokens_reused >= SHARED,
       "hits and reused tokens are counted");

    free(ref);
    slot_close(&warm); slot_close(&cold); slot_close(&forked);
}

// ---------------------------------------------------------------- the key
//
// The carried-over hazard: a prefix may only be shared between contexts whose
// tokenization AND cache bytes are identical. Text equality is not enough.
static void test_key_rejects_incompatible_snapshots(void) {
    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, 3600);

    model_params p = base_params();
    slot a;
    if (!slot_open(&a, &p)) { ck(0, "load keyed instance"); return; }

    enum { N = 40 };
    int32_t toks[N];
    fill_tokens(toks, N, a.m.n_vocab, 11);
    engine_reset(&a.e);
    engine_feed(&a.e, toks, N);
    engine_prefix_publish(&a.e, toks, N, N, 0.01);

    // same file, same text, different context geometry: the KV layout and the
    // reservations behind it both differ
    model_params q = base_params();
    q.n_ctx = CTX * 2;
    slot b;
    if (slot_open(&b, &q)) {
        ck(b.e.model_key != a.e.model_key, "context geometry is part of the key");
        prefix_reuse r = engine_prefix_reuse(&b.e, toks, N);
        ck(r.forked == 0, "a different context length does not fork");
        slot_close(&b);
    }

    // same file, same text, q8 KV: the cache bytes are a different format
    // entirely. test.gguf's head_dim may forbid q8, in which case model_load
    // clears the flag — assert on the flag that actually took effect, not the
    // one that was requested.
    model_params k8 = base_params();
    k8.kv_q8 = true;
    slot c;
    if (slot_open(&c, &k8)) {
        if (c.m.kv_q8) {
            ck(c.e.model_key != a.e.model_key, "KV type is part of the key");
            prefix_reuse r = engine_prefix_reuse(&c.e, toks, N);
            ck(r.forked == 0, "a different KV element type does not fork");
        } else {
            fprintf(stderr, "note: this model cannot store q8 KV; the KV-type "
                            "axis of the key is exercised by --kv q8 models\n");
            ck(c.e.model_key == a.e.model_key,
               "a KV type that did not take effect does not change the key");
        }
        slot_close(&c);
    }

    // an identical second instance DOES share
    slot d;
    if (slot_open(&d, &p)) {
        ck(d.e.model_key == a.e.model_key, "identical instances share a key");
        prefix_reuse r = engine_prefix_reuse(&d.e, toks, N - 1);
        ck(r.forked == N - 2, "an identical instance forks the stored prefix");
        slot_close(&d);
    }
    slot_close(&a);
}

static bool copy_file(const char *from, const char *to) {
    FILE *a = fopen(from, "rb");
    FILE *b = fopen(to, "wb");
    if (!a || !b) {
        if (a) fclose(a);
        if (b) fclose(b);
        return false;
    }
    char buf[8192];
    size_t n;
    bool ok = true;
    while ((n = fread(buf, 1, sizeof(buf), a)) > 0)
        if (fwrite(buf, 1, n, b) != n) { ok = false; break; }
    if (ferror(a)) ok = false;
    fclose(a);
    fclose(b);
    return ok;
}

static bool flip_unsampled_weight_byte(const char *path) {
    gguf_file g;
    if (!gguf_open(&g, path)) return false;
    gguf_tensor *t = gguf_find_tensor(&g, "blk.1.ffn_down.weight");
    if (!t || !t->data || t->nbytes <= 128) {
        gguf_close(&g);
        return false;
    }
    long off = (long)((const uint8_t *)t->data - (const uint8_t *)g.map + 128);
    gguf_close(&g);

    FILE *f = fopen(path, "r+b");
    if (!f) return false;
    if (fseek(f, off, SEEK_SET) != 0) { fclose(f); return false; }
    int c = fgetc(f);
    if (c == EOF) { fclose(f); return false; }
    if (fseek(f, off, SEEK_SET) != 0) { fclose(f); return false; }
    unsigned char b = (unsigned char)c ^ 1u;
    bool ok = fwrite(&b, 1, 1, f) == 1;
    // Commit it before anyone asks the OS about the file. NTFS updates a
    // directory entry's last-write time lazily, so a fresh handle opened
    // right after this can still read the pre-edit timestamp -- and the
    // identity this test is about is built from that timestamp. Flushing
    // makes the test ask about the engine rather than about how busy the
    // filesystem was.
    if (ok) ok = fflush(f) == 0;
#ifdef _WIN32
    if (ok) {
        HANDLE h = (HANDLE)_get_osfhandle(_fileno(f));
        if (h != INVALID_HANDLE_VALUE) FlushFileBuffers(h);
    }
#endif
    fclose(f);
    return ok;
}

// Windows stamps a file's last-write time from the cached system time, which
// advances on the timer tick (about 15.6 ms), so two writes inside one tick
// share a timestamp to the last bit. The identity is (size, file index,
// mtime, ctime) and an in-place edit moves only the write time, so an edit
// made in the same tick as the copy that preceded it is invisible to it.
//
// That is a fact about the clock, not about the engine, and it is why this
// check passed on one Windows machine and failed on a faster one: on the
// slower box the model load between the copy and the edit crossed a tick.
// Edit, then wait for the stamp to actually move, writing again if the wait
// alone did not do it. What is being tested is whether the engine notices a
// file whose recorded state has changed.
static bool edit_until_the_stamp_moves(const char *path) {
    uint64_t sz = 0, ino = 0;
    int64_t before = 0, ct = 0;
    if (!model_file_identity(path, NULL, &sz, &ino, &before, &ct)) return false;
    for (int attempt = 0; attempt < 20; attempt++) {
        if (!flip_unsampled_weight_byte(path)) return false;
        for (int wait = 0; wait < 10; wait++) {
            int64_t now = 0;
            if (model_file_identity(path, NULL, &sz, &ino, &now, &ct) &&
                now != before)
                return true;
            plat_sleep_ms(5);
        }
    }
    return false;
}

// R1.20: the key names the file, not how its path was spelled. The same file
// loaded as a relative and as an absolute path keyed differently until
// 2026-11-03, so a session image would not resume and two slots would not
// share a prefix. Also with the stat identity disabled, where the resolved
// path stands in for it.
// MinGW has no unsetenv; an empty value removes the variable there
#ifdef _WIN32
#define env_unset(k) _putenv_s(k, "")
#else
#define env_unset(k) unsetenv(k)
#endif
static void test_key_ignores_the_path_spelling(void) {
    char abs[4096];
    if (!plat_realpath(g_path, abs, sizeof abs)) { ck(0, "resolve the fixture path"); return; }
    const char *orig = g_path;
    for (int no_id = 0; no_id < 2; no_id++) {
        if (no_id) plat_setenv("RUNNER_TEST_NO_FILE_ID", "1");
        model_params p = base_params();
        slot a, b;
        g_path = orig;
        bool oa = slot_open(&a, &p);
        g_path = abs;
        bool ob = slot_open(&b, &p);
        g_path = orig;
        ck(oa && ob, "load the fixture by both spellings");
        if (oa && ob)
            ck(a.e.model_key == b.e.model_key,
               no_id ? "a relative and an absolute spelling share a key (resolved path)"
                     : "a relative and an absolute spelling share a key (file identity)");
        if (oa) slot_close(&a);
        if (ob) slot_close(&b);
        if (no_id) env_unset("RUNNER_TEST_NO_FILE_ID");
    }
}

// R4.26.13: the default budget a loaded model raises the cache to. Twice
// its full-context entry (one such entry under the half-budget rule), never
// below the traffic-sized floor, never above an eighth of RAM.
static void test_default_budget_bounds(void) {
    const size_t MiB = (size_t)1 << 20;
    const uint64_t GiB = (uint64_t)1 << 30;
    ck(prefix_cache_budget_for(0, 0) == PFX_BUDGET_FLOOR, "budget: no entry is the floor");
    ck(prefix_cache_budget_for(100 * MiB, 8 * GiB) == PFX_BUDGET_FLOOR,
       "budget: a small model's entry keeps the 512 MB floor");
    ck(prefix_cache_budget_for(1024 * MiB, 64 * GiB) == 2048 * MiB,
       "budget: twice a full-context entry when RAM allows");
    ck(prefix_cache_budget_for(10240 * MiB, 16 * GiB) == 2048 * MiB,
       "budget: capped at an eighth of RAM");
    ck(prefix_cache_budget_for(1024 * MiB, 2 * GiB) == PFX_BUDGET_FLOOR,
       "budget: the cap never takes it below the floor");
    ck(prefix_cache_budget_for(SIZE_MAX / 2 + 1, 0) == SIZE_MAX,
       "budget: twice a huge entry saturates instead of wrapping");
}

static void test_key_changes_after_in_place_weight_edit(void) {
    const char *orig = g_path;
    const char *tmp = "prefix-key-replaced.gguf";
    if (!copy_file(orig, tmp)) {
        ck(0, "copy model for in-place identity test");
        return;
    }

    g_path = tmp;
    model_params p = base_params();
    slot before;
    if (!slot_open(&before, &p)) {
        ck(0, "load identity fixture before edit");
        g_path = orig;
        remove(tmp);
        return;
    }
    uint64_t old_key = before.e.model_key;
    slot_close(&before);

    ck(edit_until_the_stamp_moves(tmp),
       "edit an unsampled weight byte in place, and see the stamp move");

    slot after;
    if (slot_open(&after, &p)) {
        bool changed = after.e.model_key != old_key;
        if (!changed) {
            // Name what the OS actually reported rather than leaving the
            // reader to guess which of the four inputs went stale. The
            // identity is (size, file index, mtime, ctime); a byte edited in
            // place moves none of them except the write time.
            uint64_t sz = 0, ino = 0;
            int64_t mt = 0, ct = 0;
            if (model_file_identity(tmp, NULL, &sz, &ino, &mt, &ct))
                fprintf(stderr, "  identity after the edit: size=%llu "
                        "ino=%llu mtime=%lld ctime=%lld (key unchanged at "
                        "%llu)\n", (unsigned long long)sz,
                        (unsigned long long)ino, (long long)mt, (long long)ct,
                        (unsigned long long)old_key);
            else
                fprintf(stderr, "  model_file_identity() refused the file\n");
        }
        ck(changed, "model identity changes after an in-place weight edit");
        slot_close(&after);
    } else {
        ck(0, "load identity fixture after edit");
    }

    g_path = orig;
    remove(tmp);
}

// ------------------------------------------------------------- housekeeping
static void test_eviction(void) {
    model_params p = base_params();
    slot s;
    if (!slot_open(&s, &p)) { ck(0, "load evicting instance"); return; }

    enum { N = 40 };
    int32_t toks[N];
    prefix_cache_stats st;

    // TTL: a prefix older than the TTL is gone, not merely unreported
    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, -1.0); // already expired
    fill_tokens(toks, N, s.m.n_vocab, 21);
    engine_reset(&s.e);
    engine_feed(&s.e, toks, N);
    engine_prefix_publish(&s.e, toks, N, N, 0.01);
    slot other;
    if (slot_open(&other, &p)) {
        prefix_reuse r = engine_prefix_reuse(&other.e, toks, N);
        ck(r.forked == 0, "an expired prefix is not forked");
        slot_close(&other);
    }
    prefix_cache_stats_get(&st);
    ck(st.entries == 0 && st.bytes == 0, "an expired prefix is freed");

    // budget: a store that cannot fit evicts, and never exceeds the budget
    prefix_cache_clear();
    size_t one = prefix_cache_entry_bytes(&s.m, N);
    prefix_cache_configure(one * 2 + 1, 3600);
    for (int i = 0; i < 6; i++) {
        fill_tokens(toks, N, s.m.n_vocab, 100u + (uint32_t)i);
        engine_reset(&s.e);
        engine_feed(&s.e, toks, N);
        engine_prefix_publish(&s.e, toks, N, N, 0.01);
        prefix_cache_stats_get(&st);
        ck(st.bytes <= one * 2 + 1, "the cache stays inside its byte budget");
    }
    prefix_cache_stats_get(&st);
    ck(st.entries <= 2, "the budget bounds the entry count");
    ck(st.evictions > 0, "eviction is reported");

    // a budget of zero disables the shared cache without disabling the slot's
    // own rewind
    prefix_cache_clear();
    prefix_cache_configure(0, 3600);
    fill_tokens(toks, N, s.m.n_vocab, 55);
    engine_reset(&s.e);
    engine_feed(&s.e, toks, N);
    engine_prefix_publish(&s.e, toks, N, N, 0.01);
    prefix_cache_stats_get(&st);
    ck(st.entries == 0, "a zero budget stores nothing");
    prefix_reuse r = engine_prefix_reuse(&s.e, toks, N);
    ck(r.keep == N - 1 && r.forked == 0,
       "the slot's own rewind still works with the shared cache off");

    // The half-budget truncation clamp. This path only engages when ONE
    // snapshot rivals the whole budget, which never happens at fixture scale
    // with the 512 MB default -- a 135M model's 40-token entry is a rounding
    // error against it. It is reachable in production (a long prompt on a
    // large model) and was previously uncovered, so drive it directly by
    // shrinking the budget until the fixture is "large" relative to it.
    size_t per_tok = prefix_cache_entry_bytes(&s.m, 1);
    if (per_tok == 0) {
        ck(0, "per-token KV size is measurable");
    } else {
        // budget = 40 tokens' worth => half is 20, so a 40-token store must be
        // truncated to 20 (>= PFX_MIN_TOKENS, so it still stores)
        prefix_cache_clear();
        size_t budget = 40 * per_tok;
        prefix_cache_configure(budget, 3600);
        fill_tokens(toks, N, s.m.n_vocab, 77);
        engine_reset(&s.e);
        engine_feed(&s.e, toks, N);
        engine_prefix_publish(&s.e, toks, N, N, 0.01);
        prefix_cache_stats_get(&st);
        ck(st.entries == 1, "an oversized snapshot is truncated, not dropped");
        ck(st.bytes <= budget / 2,
           "one snapshot never eats more than half the budget");

        // truncation must not poison reuse: a prefix of a prefix is still a
        // valid prefix, so a fresh slot must still fork from the short entry
        slot trunc;
        if (slot_open(&trunc, &p)) {
            prefix_reuse tr = engine_prefix_reuse(&trunc.e, toks, N);
            ck(tr.forked > 0 && tr.forked < N && tr.keep == tr.forked,
               "a truncated snapshot is still a usable prefix");
            slot_close(&trunc);
        }

        // and a budget too small to hold even PFX_MIN_TOKENS stores nothing
        // rather than storing a degenerate zero-length entry
        prefix_cache_clear();
        prefix_cache_configure(20 * per_tok, 3600);
        fill_tokens(toks, N, s.m.n_vocab, 78);
        engine_reset(&s.e);
        engine_feed(&s.e, toks, N);
        engine_prefix_publish(&s.e, toks, N, N, 0.01);
        prefix_cache_stats_get(&st);
        ck(st.entries == 0 && st.bytes == 0,
           "a budget below the minimum prefix stores nothing at all");
    }

    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, 600);
    slot_close(&s);
}

#include <pthread.h>

typedef struct {
    slot *s;
    const int32_t *toks;
    int n;
} conc_pub_arg;

static pthread_mutex_t g_conc_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_conc_cv = PTHREAD_COND_INITIALIZER;
static int  g_conc_target, g_conc_arrived, g_conc_epoch, g_conc_calls;
static int  g_conc_inflight, g_conc_peak;
static bool g_conc_hold;

static void conc_stage_barrier(void) {
    pthread_mutex_lock(&g_conc_mu);
    g_conc_calls++;
    g_conc_inflight++;
    if (g_conc_inflight > g_conc_peak) g_conc_peak = g_conc_inflight;
    pthread_cond_broadcast(&g_conc_cv);
    if (g_conc_hold) {
        while (g_conc_hold)
            pthread_cond_wait(&g_conc_cv, &g_conc_mu);
    } else if (g_conc_target > 0) {
        int ep = g_conc_epoch;
        if (++g_conc_arrived >= g_conc_target) {
            g_conc_arrived = 0;
            g_conc_epoch++;
            pthread_cond_broadcast(&g_conc_cv);
        } else {
            while (g_conc_epoch == ep)
                pthread_cond_wait(&g_conc_cv, &g_conc_mu);
        }
    }
    g_conc_inflight--;
    pthread_mutex_unlock(&g_conc_mu);
}

static void *conc_pub_worker(void *arg) {
    conc_pub_arg *a = arg;
    engine_prefix_publish(&a->s->e, a->toks, a->n, a->n, 0.01);
    return NULL;
}

static void test_concurrent_publish_dedup_and_budget(void) {
    model_params p = base_params();
    slot s[4];
    for (int i = 0; i < 4; i++) {
        if (!slot_open(&s[i], &p)) return;
    }
    if (model_has_recurrent(&s[0].m) || model_kv_ring_active(&s[0].m)) {
        for (int i = 0; i < 4; i++) slot_close(&s[i]);
        return;
    }
    enum { N = 48 };
    int32_t sib[2][N];
    for (int i = 0; i < 2; i++) {
        fill_tokens(sib[i], N, s[i].m.n_vocab, 7);
        sib[i][32] = (sib[i][32] + i) % s[i].m.n_vocab;
        engine_reset(&s[i].e);
        if (!engine_feed(&s[i].e, sib[i], N)) {
            for (int k = 0; k < 4; k++) slot_close(&s[k]);
            return;
        }
    }

    // 1. Concurrent diverging siblings (48 tokens sharing 32) must match serial (1 entry, not 2).
    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, 3600);
    engine_prefix_publish(&s[0].e, sib[0], N, N, 0.01);
    engine_prefix_publish(&s[1].e, sib[1], N, N, 0.01);
    prefix_cache_stats serial_st;
    prefix_cache_stats_get(&serial_st);

    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, 3600);
    g_conc_target = 2; g_conc_arrived = 0; g_conc_epoch = 0; g_conc_calls = 0;
    engine_test_pfx_stage_hook(conc_stage_barrier);
    conc_pub_arg a0 = { &s[0], sib[0], N }, a1 = { &s[1], sib[1], N };
    pthread_t th0;
    pthread_create(&th0, NULL, conc_pub_worker, &a0);
    conc_pub_worker(&a1);
    pthread_join(th0, NULL);
    engine_test_pfx_stage_hook(NULL);
    prefix_cache_stats conc_st;
    prefix_cache_stats_get(&conc_st);
    ck(g_conc_calls == 2, "concurrent sibling publishers both reached unlocked staging");
    ck(conc_st.entries == serial_st.entries && conc_st.bytes == serial_st.bytes,
       "concurrent diverging-sibling publish matches serial entry count and bytes");

    // 2. Fully pinned cache rejects new publish under lock BEFORE unlocked staging / pfx_save.
    size_t entry_b = prefix_cache_entry_bytes(&s[0].m, N);
    prefix_cache_clear();
    prefix_cache_configure(entry_b * 2, 3600);
    ck(prefix_context_pin(&s[0].e, "pin0", sib[0], N) == N, "pin0 fits");
    ck(prefix_context_pin(&s[1].e, "pin1", sib[1], N) == N, "pin1 fills budget");
    int32_t distinct[4][N];
    for (int i = 0; i < 4; i++) {
        fill_tokens(distinct[i], N, s[i].m.n_vocab, 100 + i * 31);
        distinct[i][0] = (distinct[i][0] + i + 3) % s[i].m.n_vocab;
        engine_reset(&s[i].e);
        engine_feed(&s[i].e, distinct[i], N);
    }
    g_conc_target = 0; g_conc_calls = 0;
    engine_test_pfx_stage_hook(conc_stage_barrier);
    engine_prefix_publish(&s[2].e, distinct[2], N, N, 0.01);
    engine_test_pfx_stage_hook(NULL);
    prefix_cache_stats pin_st;
    prefix_cache_stats_get(&pin_st);
    ck(g_conc_calls == 0, "fully pinned cache declines publish before unlocked staging");
    ck(pin_st.bytes == entry_b * 2 && pin_st.entries == 2, "pinned budget stays exact");

    // 3. While 2 publishers hold the entire 2-entry budget in-flight, 2 additional publishers
    //    decline immediately under lock before unlocked staging / pfx_save.
    prefix_cache_clear();
    prefix_cache_configure(entry_b * 2, 3600);
    g_conc_target = 0; g_conc_calls = 0; g_conc_inflight = 0; g_conc_peak = 0; g_conc_hold = true;
    engine_test_pfx_stage_hook(conc_stage_barrier);
    conc_pub_arg da[2] = { { &s[0], distinct[0], N }, { &s[1], distinct[1], N } };
    pthread_t dth[2];
    pthread_create(&dth[0], NULL, conc_pub_worker, &da[0]);
    pthread_create(&dth[1], NULL, conc_pub_worker, &da[1]);
    pthread_mutex_lock(&g_conc_mu);
    while (g_conc_inflight < 2)
        pthread_cond_wait(&g_conc_cv, &g_conc_mu);
    pthread_mutex_unlock(&g_conc_mu);

    // Both slots 0 & 1 are now inside unlocked staging holding 2 * entry_b reserved bytes.
    engine_prefix_publish(&s[2].e, distinct[2], N, N, 0.01);
    engine_prefix_publish(&s[3].e, distinct[3], N, N, 0.01);
    ck(g_conc_calls == 2 && g_conc_peak == 2,
       "in-flight staging reservations block excess concurrent publishers before pfx_save");

    pthread_mutex_lock(&g_conc_mu);
    g_conc_hold = false;
    pthread_cond_broadcast(&g_conc_cv);
    pthread_mutex_unlock(&g_conc_mu);
    pthread_join(dth[0], NULL);
    pthread_join(dth[1], NULL);
    engine_test_pfx_stage_hook(NULL);
    prefix_cache_stats cap_st;
    prefix_cache_stats_get(&cap_st);
    ck(cap_st.bytes == entry_b * 2 && cap_st.entries == 2,
       "concurrent publishers never exceed cache budget");

    prefix_cache_clear();
    prefix_cache_configure(64u * 1024 * 1024, 600);
    for (int i = 0; i < 4; i++) slot_close(&s[i]);
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc > 1) g_path = argv[1];
    if (argc > 2) g_batch = atoi(argv[2]);
    if (g_batch < 1 || g_batch > BATCH_MAX) {
        fprintf(stderr, "test-prefix: the chunk must be 1..%d\n", BATCH_MAX);
        return 2;
    }
    f16_init();
    test_hist_tracks_kv_on_overflow();
    test_abandoned_step_drops_its_row();
    test_fork_is_bit_identical();
    test_key_rejects_incompatible_snapshots();
    test_key_changes_after_in_place_weight_edit();
    test_default_budget_bounds();
    test_key_ignores_the_path_spelling();
    test_eviction();
    test_concurrent_publish_dedup_and_budget();
    if (g_fail) { fprintf(stderr, "test-prefix FAILED\n"); return 1; }
    fprintf(stderr, "test-prefix: all checks passed\n");
    return 0;
}
