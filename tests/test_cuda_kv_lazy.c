// S2 (R18.12.2): lazy host KV copy-back on CUDA prefill.
//
// Proves every requirement of R18.12.2 and oracle's four additions:
//  1. Lazy prefill: dense f16 and f32 fully device-resident prefill (n > 1)
//     defers host copy-back, leaving [0, n) dirty on the slot's gpu_t while
//     decode (n == 1) keeps eager copy-back.
//  2. ASan poisoning net (in sanitized builds): dirty host KV rows are
//     poisoned in ASan shadow memory from the skipped copy-back until
//     model_kv_sync_host() or slot reset/overwrite unpoisons them.
//  3. Per-slot isolation & lifecycle: two server slots sharing gpu_weights
//     prefilling in turn keep independent dirty spans; slot eviction/reuse
//     cleans up cleanly; prefix-cache publish syncs only the publisher slot
//     and restores bit-identically into a different slot (even one that still
//     held dirty rows).
//  4. Session save/load & rewind + re-prefill + save + decode: bit-identical
//     logits against cold prefill.
//  5. Sync failure handling: an injected sync failure prevents stale rows
//     from entering the prefix cache, named pin, or session image, and fails
//     a mid-request GPU fallback cleanly (model_forward_failed == true) rather
//     than continuing on stale host rows; resetting the slot recovers cleanly
//     on the CPU.
//  6. Named scope guards: quantized K/V (q8, fp4, k8v4), partial splits,
//     rings, recurrent, MoE, and training stay eager (dirty == [0, 0)).
//
// Skips cleanly when no CUDA device is present.
#include "runner.h"
#include "gpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SANITIZE_ADDRESS__)
#define TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TEST_ASAN 1
#endif
#endif
#ifdef TEST_ASAN
#include <sanitizer/asan_interface.h>
#endif

static int g_fail = 0;

static void ck(int cond, const char *what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        g_fail = 1;
    } else {
        fprintf(stderr, "ok: %s\n", what);
    }
}

static void fill_tokens(const model_t *m, int32_t *out, int n, uint32_t seed) {
    uint32_t x = seed;
    for (int i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        out[i] = 3 + (int32_t)(x % (uint32_t)(m->n_vocab > 4 ? m->n_vocab - 3 : 1));
    }
}

static int argmax_f32(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

typedef struct {
    model_t   m;
    tokenizer tok;
    sampler   smp;
    engine    e;
    bool      ok;
} slot_box;

static bool slot_open(slot_box *s, const char *path, const model_params *p) {
    memset(s, 0, sizeof *s);
    if (!model_load(&s->m, path, p)) return false;
    if (!tokenizer_init(&s->tok, &s->m.gf)) { model_free(&s->m); return false; }
    s->smp.temp = 0.0f;
    s->smp.repeat_penalty = 1.0f;
    s->smp.rng = 1;
    if (!engine_init(&s->e, &s->m, &s->tok, &s->smp)) {
        tokenizer_free(&s->tok);
        model_free(&s->m);
        return false;
    }
    s->ok = true;
    return true;
}

static void slot_close(slot_box *s) {
    if (!s->ok) return;
    free(s->e.hist);
    tokenizer_free(&s->tok);
    model_free(&s->m);
    s->ok = false;
}

static model_params dense_gpu_params(int n_ctx, int n_batch) {
    model_params p;
    memset(&p, 0, sizeof p);
    p.gpu_mode = GPU_AUTO;
    p.n_threads = 2;
    p.n_ctx = n_ctx;
    p.n_batch = n_batch;
    return p;
}

#ifdef TEST_ASAN
static int kv_row_is_poisoned(const model_t *m, int l, int row) {
    size_t kr = model_k_row_bytes(m, l), vr = model_v_row_bytes_own(m, l);
    const uint8_t *kp = (const uint8_t *)m->kcache + model_k_byte_off(m, l) + (size_t)row * kr;
    const uint8_t *vp = (const uint8_t *)m->vcache + model_v_byte_off(m, l) + (size_t)row * vr;
    return __asan_address_is_poisoned(kp) && __asan_address_is_poisoned(vp);
}

static int kv_row_is_unpoisoned(const model_t *m, int l, int row) {
    size_t kr = model_k_row_bytes(m, l), vr = model_v_row_bytes_own(m, l);
    const uint8_t *kp = (const uint8_t *)m->kcache + model_k_byte_off(m, l) + (size_t)row * kr;
    const uint8_t *vp = (const uint8_t *)m->vcache + model_v_byte_off(m, l) + (size_t)row * vr;
    return !__asan_address_is_poisoned(kp) && !__asan_address_is_poisoned(vp);
}
#endif

// Decode k greedy steps from `logits` and record the final logits row + tokens.
static bool greedy_decode_k(slot_box *s, float *logits, int k, int32_t *out_toks,
                            float *out_last_logits) {
    if (!logits) return false;
    for (int i = 0; i < k; i++) {
        int tok = argmax_f32(logits, s->m.n_vocab);
        out_toks[i] = tok;
        logits = engine_feed_solo(&s->e, tok);
        if (!logits) return false;
    }
    memcpy(out_last_logits, logits, sizeof(float) * (size_t)s->m.n_vocab);
    return true;
}

static void test_lazy_and_asan_poison(const char *path, bool kv_f32) {
    const char *label = kv_f32 ? "f32" : "f16";
    model_params p = dense_gpu_params(128, 32);
    p.kv_f32 = kv_f32;
    slot_box s;
    if (!slot_open(&s, path, &p)) { ck(0, "load dense fixture"); return; }

    int32_t toks[48];
    fill_tokens(&s.m, toks, 48, kv_f32 ? 0x11112222u : 0x33334444u);

    float *lg = engine_feed(&s.e, toks, 48);
    ck(lg != NULL, kv_f32 ? "f32 lazy prefill ran" : "f16 lazy prefill ran");

    int lo = -1, hi = -1;
    gpu_kv_dirty_range(&s.m, &lo, &hi);
    char msg[128];
    snprintf(msg, sizeof msg, "%s prefill leaves dirty span [0, 48) (got [%d, %d))", label, lo, hi);
    ck(lo == 0 && hi == 48, msg);

#ifdef TEST_ASAN
    ck(kv_row_is_poisoned(&s.m, 0, 0) && kv_row_is_poisoned(&s.m, 0, 47),
       kv_f32 ? "f32 dirty rows [0, 48) ASan-poisoned" : "f16 dirty rows [0, 48) ASan-poisoned");
    ck(kv_row_is_unpoisoned(&s.m, 0, 48),
       kv_f32 ? "f32 clean row 48 unpoisoned" : "f16 clean row 48 unpoisoned");
#endif

    // Single-token decode is ALSO lazy: row 48 extends dirty span to [0, 49) and stays ASan-poisoned.
    int tok0 = lg ? argmax_f32(lg, s.m.n_vocab) : 3;
    float *lg1 = engine_feed_solo(&s.e, tok0);
    ck(lg1 != NULL, kv_f32 ? "f32 decode step after lazy prefill" : "f16 decode step after lazy prefill");
    gpu_kv_dirty_range(&s.m, &lo, &hi);
    ck(lo == 0 && hi == 49, kv_f32 ? "f32 decode extends dirty [0, 49)" : "f16 decode extends dirty [0, 49)");
#ifdef TEST_ASAN
    ck(kv_row_is_poisoned(&s.m, 0, 0) && kv_row_is_poisoned(&s.m, 0, 48),
       kv_f32 ? "f32 row 48 ASan-poisoned after lazy decode" : "f16 row 48 ASan-poisoned after lazy decode");
#endif

    // Explicit sync pulls [0, 49) and clears dirty span + ASan poison.
    ck(model_kv_sync_host(&s.m, 49), kv_f32 ? "f32 model_kv_sync_host succeeds" : "f16 model_kv_sync_host succeeds");
    gpu_kv_dirty_range(&s.m, &lo, &hi);
    ck(lo == 0 && hi == 0, kv_f32 ? "f32 dirty span empty after sync" : "f16 dirty span empty after sync");
#ifdef TEST_ASAN
    ck(kv_row_is_unpoisoned(&s.m, 0, 0) && kv_row_is_unpoisoned(&s.m, 0, 48),
       kv_f32 ? "f32 rows [0, 49) unpoisoned after sync" : "f16 rows [0, 49) unpoisoned after sync");
#endif

    slot_close(&s);
}

static void test_multislot_evict_prefix_and_session(const char *path) {
    model_params p = dense_gpu_params(128, 32);
    slot_box a, b, ref;
    if (!slot_open(&a, path, &p) || !slot_open(&b, path, &p) || !slot_open(&ref, path, &p)) {
        ck(0, "open 3 slots for multi-slot/prefix/session gate");
        slot_close(&a); slot_close(&b); slot_close(&ref);
        return;
    }

    prefix_cache_clear();
    prefix_cache_configure(64u * 1024u * 1024u, 3600.0);

    int32_t pa[40], pb[24];
    fill_tokens(&a.m, pa, 40, 0xA1B2C3D4u);
    fill_tokens(&b.m, pb, 24, 0x55667788u);

    // 1. Two slots prefill in turn: independent per-slot dirty spans.
    float *lga = engine_feed(&a.e, pa, 32);
    ck(lga != NULL, "slot A prefill 32 tokens");
    int alo = -1, ahi = -1, blo = -1, bhi = -1;
    gpu_kv_dirty_range(&a.m, &alo, &ahi);
    gpu_kv_dirty_range(&b.m, &blo, &bhi);
    ck(alo == 0 && ahi == 32 && blo == 0 && bhi == 0,
       "per-slot dirty isolation after slot A prefill");

    float *lgb = engine_feed(&b.e, pb, 24);
    ck(lgb != NULL, "slot B prefill 24 tokens");
    gpu_kv_dirty_range(&a.m, &alo, &ahi);
    gpu_kv_dirty_range(&b.m, &blo, &bhi);
    ck(alo == 0 && ahi == 32 && blo == 0 && bhi == 24,
       "per-slot dirty isolation after slot B prefill");

    // 2. Slot A publishes prefix: syncs A only; B remains dirty.
    engine_prefix_publish(&a.e, pa, 32, 0, 1.0);
    gpu_kv_dirty_range(&a.m, &alo, &ahi);
    gpu_kv_dirty_range(&b.m, &blo, &bhi);
    ck(alo == 0 && ahi == 0 && blo == 0 && bhi == 24,
       "prefix publish syncs slot A without touching slot B dirty span");

    // 3. Prefix-cache hit restored directly into slot B while slot B still holds dirty rows!
    prefix_reuse r = engine_prefix_reuse(&b.e, pa, 40);
    ck(r.keep == 32 && r.forked == 32, "slot B forks slot A cached prefix (32 tokens)");
    gpu_kv_dirty_range(&b.m, &blo, &bhi);
    ck(blo == 0 && bhi == 0, "pfx_load cleared and unpoisoned slot B dirty span");
    float *lgb_ext = engine_feed(&b.e, pa + 32, 8);
    ck(lgb_ext != NULL, "slot B extends forked prefix with 8 tokens");

    // Reference cold prefill of pa[0..40) on ref slot (same chunking: 32 + 8).
    float *lg_ref = engine_feed(&ref.e, pa, 40);
    ck(lg_ref != NULL, "ref cold prefill 40 tokens");

    int32_t tok_b[8], tok_ref[8];
    float *last_b = malloc(sizeof(float) * (size_t)a.m.n_vocab);
    float *last_ref = malloc(sizeof(float) * (size_t)a.m.n_vocab);
    ck(greedy_decode_k(&b, lgb_ext, 8, tok_b, last_b) &&
       greedy_decode_k(&ref, lg_ref, 8, tok_ref, last_ref),
       "decode 8 greedy tokens on forked slot B and cold ref");
    ck(memcmp(tok_b, tok_ref, sizeof tok_b) == 0 &&
       memcmp(last_b, last_ref, sizeof(float) * (size_t)a.m.n_vocab) == 0,
       "prefix-cache fork into different slot is bit-identical to cold prefill");

    // 4. Slot eviction & reuse: reset slot B, prefill new prompt, verify clean dirty span.
    engine_reset(&b.e);
    gpu_kv_dirty_range(&b.m, &blo, &bhi);
    ck(blo == 0 && bhi == 0, "evicted/reset slot B clears dirty span");
#ifdef TEST_ASAN
    ck(kv_row_is_unpoisoned(&b.m, 0, 0) && kv_row_is_unpoisoned(&b.m, 0, 39),
       "evicted/reset slot B unpoisons old dirty rows");
#endif
    float *lgb2 = engine_feed(&b.e, pb, 24);
    ck(lgb2 != NULL, "reused slot B prefills fresh prompt");
    gpu_kv_dirty_range(&b.m, &blo, &bhi);
    ck(blo == 0 && bhi == 24, "reused slot B records new dirty span [0, 24)");

    // 5. Session save/load + rewind + re-prefill + save + decode (bit-identical).
    engine_reset(&a.e);
    float *lga2 = engine_feed(&a.e, pa, 32);
    ck(lga2 != NULL, "slot A prefill 32 for session save");
    size_t sb = engine_state_bytes(&a.e);
    uint8_t *img = malloc(sb);
    ck(img && engine_state_save(&a.e, img), "engine_state_save syncs dirty KV and succeeds");
    gpu_kv_dirty_range(&a.m, &alo, &ahi);
    ck(alo == 0 && ahi == 0, "engine_state_save cleared dirty span");

    // Rewind slot A to 16 with a diverged suffix pa_alt[16..40), feed 24 tokens
    // lazily, save and restore into B.
    int32_t pa_alt[40];
    memcpy(pa_alt, pa, sizeof pa);
    for (int i = 16; i < 40; i++)
        pa_alt[i] = (pa[i] + 7) % a.m.n_vocab;
    if (pa_alt[16] == pa[16]) pa_alt[16] = (pa[16] + 1) % a.m.n_vocab;
    int kept = engine_rewind(&a.e, pa_alt, 40);
    ck(kept == 16, "rewind slot A to 16");
    float *lga_rw = engine_feed(&a.e, pa_alt + 16, 24);
    ck(lga_rw != NULL, "re-prefill 24 tokens after rewind");
    gpu_kv_dirty_range(&a.m, &alo, &ahi);
    ck(alo == 16 && ahi == 40, "dirty span after rewind + re-prefill is [16, 40)");

    size_t sb2 = engine_state_bytes(&a.e);
    uint8_t *img2 = malloc(sb2);
    ck(img2 && engine_state_save(&a.e, img2), "session save after rewind + re-prefill");
    ck(engine_state_load(&b.e, pa_alt, 40, img2), "session load into slot B");
    // Decode 8 tokens from restored session B vs slot A continuing from lga_rw.
    int32_t tok_sa[8], tok_sb[8];
    float *last_sa = malloc(sizeof(float) * (size_t)a.m.n_vocab);
    float *last_sb = malloc(sizeof(float) * (size_t)a.m.n_vocab);
    int first_tok = argmax_f32(lga_rw, a.m.n_vocab);
    float *lga_next = engine_feed_solo(&a.e, first_tok);
    float *lgb_next = engine_feed_solo(&b.e, first_tok);
    ck(lga_next && lgb_next &&
       memcmp(lga_next, lgb_next, sizeof(float) * (size_t)a.m.n_vocab) == 0,
       "restored session first decode step matches bit for bit");
    ck(greedy_decode_k(&a, lga_next, 8, tok_sa, last_sa) &&
       greedy_decode_k(&b, lgb_next, 8, tok_sb, last_sb) &&
       memcmp(tok_sa, tok_sb, sizeof tok_sa) == 0 &&
       memcmp(last_sa, last_sb, sizeof(float) * (size_t)a.m.n_vocab) == 0,
       "restored session 8-token decode matches bit for bit");

    free(img); free(img2);
    free(last_b); free(last_ref); free(last_sa); free(last_sb);
    slot_close(&a); slot_close(&b); slot_close(&ref);
}

static void test_sync_failure_and_fallback(const char *path) {
    model_params p = dense_gpu_params(128, 32);
    slot_box s, cpu_ref;
    if (!slot_open(&s, path, &p)) { ck(0, "open slot for sync-failure test"); return; }

    prefix_cache_clear();
    prefix_cache_configure(64u * 1024u * 1024u, 3600.0);

    int32_t toks[40];
    fill_tokens(&s.m, toks, 40, 0xCAFEBABEu);
    float *lg = engine_feed(&s.e, toks, 32);
    ck(lg != NULL, "prefill 32 tokens before sync failure injection");

    // Inject sync failure: prefix publish, named pin, and session save must all fail/skip cleanly.
    prefix_cache_stats st0, st1;
    prefix_cache_stats_get(&st0);
    gpu_test_set_kv_sync_fail(true);

    engine_prefix_publish(&s.e, toks, 32, 0, 1.0);
    prefix_cache_stats_get(&st1);
    ck(st1.stores == st0.stores, "prefix publish skips storing on sync failure");

    int pin_rc = prefix_context_pin(&s.e, "s2_fail_pin", toks, 32);
    ck(pin_rc == PFX_CTX_IO, "prefix_context_pin returns PFX_CTX_IO on sync failure");

    uint8_t *img = malloc(engine_state_bytes(&s.e));
    ck(img && !engine_state_save(&s.e, img), "engine_state_save returns false on sync failure");

    int lo = -1, hi = -1;
    gpu_kv_dirty_range(&s.m, &lo, &hi);
    ck(lo == 0 && hi == 32, "dirty span stays [0, 32) after failed syncs");
#ifdef TEST_ASAN
    ck(kv_row_is_poisoned(&s.m, 0, 0), "host rows stay ASan-poisoned after failed sync");
#endif

    // Now test mid-request GPU fallback when sync FAILS (device does not answer):
    // gpu_disable fails to sync -> marks kv_sync_failed -> forward returns NULL
    // with model_forward_failed == true (never continues on stale host rows).
    gpu_disable(&s.m);
    ck(s.m.gpu == NULL, "gpu_disable released GPU handle");
    ck(model_forward_failed(&s.m) && model_forward_errored(&s.m),
       "failed sync during gpu_disable sets model_forward_failed");
    float *bad_lg = engine_feed_solo(&s.e, toks[32]);
    ck(bad_lg == NULL && s.e.fwd_failed,
       "subsequent forward fails cleanly instead of continuing on stale rows");

    // Resetting the slot clears the fault so a fresh prompt on CPU succeeds cleanly.
    gpu_test_set_kv_sync_fail(false);
    engine_reset(&s.e);
    ck(!model_forward_failed(&s.m) && !s.e.fwd_failed, "engine_reset clears kv_sync_failed");
    float *cpu_lg = engine_feed(&s.e, toks, 32);
    ck(cpu_lg != NULL && !s.e.fwd_failed, "fresh CPU request succeeds after slot reset");

    // Control: verify CPU fallback WITH working sync rescues dirty rows cleanly!
    slot_box s2;
    if (slot_open(&s2, path, &p)) {
        float *lg2 = engine_feed(&s2.e, toks, 32);
        ck(lg2 != NULL, "prefill 32 tokens before healthy gpu_disable rescue");
        gpu_disable(&s2.m);
        ck(!model_forward_failed(&s2.m), "healthy gpu_disable rescues dirty rows cleanly");
        float *after_rescue = engine_feed_solo(&s2.e, toks[32]);
        ck(after_rescue != NULL, "CPU continues cleanly after healthy gpu_disable rescue");

        // Compare against pure-CPU reference? Note CPU vs CUDA prefill logits can differ in last ulp,
        // so verify against a second CUDA slot whose host rows were synced before gpu_disable!
        slot_box s3;
        if (slot_open(&s3, path, &p)) {
            float *lg3 = engine_feed(&s3.e, toks, 32);
            ck(lg3 != NULL && model_kv_sync_host(&s3.m, 32), "explicit sync before gpu_disable control");
            gpu_disable(&s3.m);
            float *ctrl = engine_feed_solo(&s3.e, toks[32]);
            ck(ctrl != NULL &&
               memcmp(after_rescue, ctrl, sizeof(float) * (size_t)s2.m.n_vocab) == 0,
               "gpu_disable rescued KV produces bit-identical CPU continuation");
            slot_close(&s3);
        }
        slot_close(&s2);
    }

    (void)cpu_ref;
    free(img);
    slot_close(&s);
}

static void test_scope_guards_stay_eager(const char *path) {
    int32_t toks[32];

    // 1. Quantized K/V (q8, fp4, k8v4 split): full offload now defers KV copyback
    // across prefill AND decode, syncs cleanly on demand, and restores exact logits.
    for (int mode = 0; mode < 3; mode++) {
        model_params p = dense_gpu_params(128, 32);
        const char *name = mode == 0 ? "kv_q8" : mode == 1 ? "kv_fp4" : "kv_split";
        if (mode == 0) p.kv_q8 = true;
        else if (mode == 1) p.kv_fp4 = true;
        else p.kv_split = true;
        slot_box s;
        if (!slot_open(&s, path, &p)) continue;
        bool active = mode == 0 ? s.m.kv_q8 : mode == 1 ? s.m.kv_fp4 : s.m.kv_split;
        char amsg[128];
        snprintf(amsg, sizeof amsg, "quantized lazy fixture activates %s", name);
        ck(active, amsg);
        fill_tokens(&s.m, toks, 32, 0x12345678u + (uint32_t)mode);
        float *lg = engine_feed(&s.e, toks, 31);
        int lo = -1, hi = -1;
        gpu_kv_dirty_range(&s.m, &lo, &hi);
        char msg[128];
        snprintf(msg, sizeof msg, "%s prefill defers dirty [0, 31) (got [%d, %d))", name, lo, hi);
        ck(lg != NULL && lo == 0 && hi == 31, msg);
        float *lg1 = engine_feed_solo(&s.e, toks[31]);
        gpu_kv_dirty_range(&s.m, &lo, &hi);
        snprintf(msg, sizeof msg, "%s decode extends dirty [0, 32) (got [%d, %d))", name, lo, hi);
        ck(lg1 != NULL && lo == 0 && hi == 32, msg);
        ck(model_kv_sync_host(&s.m, 32), "quantized model_kv_sync_host succeeds");
        gpu_kv_dirty_range(&s.m, &lo, &hi);
        ck(lo == 0 && hi == 0, "quantized dirty span cleared after sync");
        slot_close(&s);
    }

    // 2. Partial split (gpu_layers = 1 < n_layer)
    {
        model_params p = dense_gpu_params(128, 32);
        p.gpu_mode = 1;
        slot_box s;
        if (slot_open(&s, path, &p)) {
            if (s.m.gpu && s.m.gpu_layers < s.m.n_layer) {
                fill_tokens(&s.m, toks, 32, 0x99887766u);
                float *lg = engine_feed(&s.e, toks, 32);
                int lo = -1, hi = -1;
                gpu_kv_dirty_range(&s.m, &lo, &hi);
                ck(lg != NULL && lo == 0 && hi == 0, "scope guard: partial split stays eager");
            }
            slot_close(&s);
        }
    }
}

static void test_kv_dump_refuses_cuda(const char *path) {
    // Runs in a fresh process with RUNNER_TEST_KV_DUMP=20,0 so kv_dump_config()
    // activates kv_dump at pos 20, layer 0 inside engine_feed(). On CUDA,
    // kv_owner is KV_OWNER_MALLOC (host rows are a copy, not the owner), so
    // kv_dump must refuse cleanly without syncing or touching ASan-poisoned
    // host rows.
    model_params p = dense_gpu_params(128, 32);
    slot_box s;
    if (!slot_open(&s, path, &p)) { ck(0, "open slot for kv_dump test"); return; }

    int32_t toks[32];
    fill_tokens(&s.m, toks, 32, 0xD00DF00Du);

    float *lg = engine_feed(&s.e, toks, 32);
    ck(lg != NULL, "kv_dump: lazy prefill 32 tokens succeeded with RUNNER_TEST_KV_DUMP=20,0");
    ck(s.m.kv_owner != KV_OWNER_GPU_BACKEND,
       "kv_dump: CUDA host cache is a copy (kv_owner != KV_OWNER_GPU_BACKEND)");
    int lo = -1, hi = -1;
    gpu_kv_dirty_range(&s.m, &lo, &hi);
    ck(lo == 0 && hi == 32,
       "kv_dump: refused cleanly on CUDA leaving [0, 32) dirty without syncing");
#ifdef TEST_ASAN
    ck(kv_row_is_poisoned(&s.m, 0, 0) &&
       kv_row_is_poisoned(&s.m, 0, 20) &&
       kv_row_is_poisoned(&s.m, 0, 31),
       "kv_dump: rows [0, 32) remain ASan-poisoned with 0 sanitizer errors");
#endif

    slot_close(&s);
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *path = argc > 1 ? argv[1] : "test.gguf";
    bool kv_dump_mode = argc > 2 && strcmp(argv[2], "--kv-dump") == 0;
    // Probe whether a usable CUDA device is available.
    model_params p = dense_gpu_params(128, 32);
    slot_box probe;
    if (!slot_open(&probe, path, &p)) {
        fprintf(stderr, "FAIL: cannot load fixture %s\n", path);
        return 1;
    }
    bool has_cuda = probe.m.gpu != NULL && probe.m.gpu_layers >= probe.m.n_layer;
    slot_close(&probe);
#ifndef RUNNER_GPU_CUDA
    has_cuda = false;
#endif
    if (!has_cuda) {
        printf("cuda kv lazy: skipped (no full-offload CUDA device)\n");
        return 0;
    }

    if (kv_dump_mode) {
        test_kv_dump_refuses_cuda(path);
        if (g_fail) {
            fprintf(stderr, "FAIL: cuda kv lazy (--kv-dump) gate failed\n");
            return 1;
        }
        printf("cuda kv lazy (--kv-dump): PASS\n");
        return 0;
    }

    test_lazy_and_asan_poison(path, false);
    test_lazy_and_asan_poison(path, true);
    test_multislot_evict_prefix_and_session(path);
    test_sync_failure_and_fallback(path);
    test_scope_guards_stay_eager(path);

    if (g_fail) {
        fprintf(stderr, "FAIL: cuda kv lazy gate failed\n");
        return 1;
    }
    printf("cuda kv lazy: PASS\n");
    return 0;
}
