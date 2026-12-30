// Model residency and connection admission. Lifted out of server.c (RNR-019).
//
// Residency is the -m swap registry: at most one model resident at a time,
// loaded on demand, unloaded after --ttl idle seconds or on POST /unload. The
// load itself deliberately runs without SV.swap_mu held -- a multi-GB mmap or
// a --wait-for-vram queue wait must never block /unload or shutdown.
//
// Admission is the connection queue, which is the server's backpressure.
#include "server_int.h"
#include "scheduler.h"
#include "json.h"
#include "compat.h"
#include "envelope.h"
#include "provenance.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

server_state SV;

int resident_load(void) {
    return atomic_load_explicit(&SV.resident, memory_order_relaxed);
}

void resident_store(int v) {
    atomic_store_explicit(&SV.resident, v, memory_order_relaxed);
}

int context_load(void) {
    return atomic_load_explicit(&SV.ctx_size, memory_order_relaxed);
}

void context_store(int value) {
    atomic_store_explicit(&SV.ctx_size, value, memory_order_relaxed);
}

void unload_resident(void) {
    int res = resident_load();
    if (res < 0) return;
    if (SV.draft && SV.draft->dflash) unload_draft();
    slot_t *s = &SV.slots[0];
    // not on a start that was refused: that is a release, not a swap event,
    // and it would follow the refusal's own error line
    if (!SV.start_refused) fprintf(stderr, "swap: unloading %s\n", SV.reg[res].name);
    tokenizer_free(s->tok);
    model_free(s->m);
    // single-model serve borrows main()'s stack containers for the first
    // residency; only heap containers from a swap_to() reload are freed
    if (!SV.borrowed) { free(s->tok); free(s->m); }
    SV.borrowed = false;
    s->m = NULL;
    s->tok = NULL;
    s->e.m = NULL;
    s->e.tok = NULL;
    context_store(0);
    resident_store(-1);
    provenance_note_unload();
}

void unload_draft(void) {
    if (!SV.draft) return;
    model_free(SV.draft);
    free(SV.draft);
    SV.draft = NULL;
    for (int i = 0; i < SV.n_slots; i++) SV.slots[i].e.dm = NULL;
}

// Answer POST /unload from any thread. The memory is given back immediately
// when the server is idle; when a load or a generation is in flight the wish
// is recorded and honoured at the next safe boundary instead of blocking the
// caller — /unload exists so an operator can reclaim memory, and "scheduled"
// answered now beats "done" answered after a 300s --wait-for-vram queue. An
// in-flight load is additionally cancelled at its next wait poll.
//
// A server with no registry (SV.n_reg == 0) cannot honour it at all. That is
// exactly one configuration: a single model served with --parallel N>1, whose
// slots hold the model directly rather than through the registry (server.c
// only joins it when parallel == 1). This used to answer {"status":"ok"} after
// freeing nothing but the prefix cache, so an operator reclaiming memory was
// told the weights and KV were gone while every byte stayed resident -- and
// nothing on the wire let them find out. 409, not 200: the request is
// well-formed and the route exists, what refuses it is the current state of
// the server, and that state is fixed for the process's lifetime, so this is
// not the "retry later" that a 503 would promise.
void handle_unload(sock_t fd) {
    if (SV.n_reg == 0) {
        // sized against send_error_detail's 384-byte escape buffer
        char msg[384];
        snprintf(msg, sizeof(msg),
                 "cannot unload: with --parallel %d and a single model the "
                 "slots hold the model directly and never join the registry, "
                 "so an unload would free nothing -- the weights and every "
                 "slot KV cache would stay resident. Serve with --parallel 1 "
                 "for an unloadable server, or POST "
                 "/v1/runner/prefix-cache/clear to release the prefix cache.",
                 SV.n_slots);
        send_error_detail(fd, 409, msg, NULL, "unload_unsupported");
        return;
    }
    bool deferred = false;
    // A request whose reply has already reached its client is still counted
    // active until its slot finishes the bookkeeping after the send. A client
    // that unloads the moment its completion returns used to land in that
    // window and get "deferred", with the model still mapped for a moment:
    // on Windows a mapped file cannot be truncated, so replacing the model
    // right after a 200 failed with EINVAL (test_oms, main CI 2026-11-01).
    // Wait out that tail, bounded, before deferring: a real generation still
    // gets its prompt "deferred" answer, a finished one no longer does.
    double tail_end = now_s() + 0.25;
    pthread_mutex_lock(&SV.swap_mu);
    while (!SV.loading && atomic_load(&SV.active_requests) > 0 &&
           now_s() < tail_end) {
        pthread_mutex_unlock(&SV.swap_mu);
        plat_sleep_ms(1);
        pthread_mutex_lock(&SV.swap_mu);
    }
    if (SV.loading) {
        SV.pending_unload = true;
        atomic_store(&SV.load_cancel, 1);   // a queued --wait-for-vram load gives up now
        deferred = true;
    } else if (atomic_load(&SV.active_requests) > 0) {
        SV.pending_unload = true;   // freed when the last request finishes
        deferred = true;
    } else {
        unload_draft();
        unload_resident();
    }
    pthread_mutex_unlock(&SV.swap_mu);
    // /unload means "give the memory back now", so the snapshots go too.
    // A model *swap* deliberately keeps them: surviving a swap is the
    // whole point of snapshotting a prefix instead of holding a slot.
    prefix_cache_clear();
    const char *b = deferred ? "{\"status\":\"ok\",\"deferred\":true}"
                             : "{\"status\":\"ok\"}";
    send_response(fd, 200, "application/json", b, strlen(b));
}

// Whether any client in the queue may still want an answer. Swap mode has one
// slot, so a queued request is unread and could want any model. Its socket can
// be called gone only when it closed having sent nothing: with bytes unread, a
// close behind them does not show, and a half close (a client still waiting
// for its answer) looks the same. Those count as live, as does anything the
// peek cannot tell. Wrongly live costs a wait nobody needed, as before;
// wrongly gone would cost a live client its place in the VRAM queue.
static bool queue_has_live_client(void) {
    int cap = (int)(sizeof(SV.q.fds) / sizeof(sock_t));
    bool live = false;
    pthread_mutex_lock(&SV.q.mu);
    for (int i = 0; i < SV.q.count && !live; i++)
        live = !sock_peer_closed(SV.q.fds[(SV.q.head + i) % cap]);
    pthread_mutex_unlock(&SV.q.mu);
    return live;
}

// Asked at each poll of the --wait-for-vram queue, on the loading thread, and
// nowhere after it: a client that goes once the load is admitted costs nothing,
// and the finished load stays for the next one. Setting load_cancel sends the
// stopped wait down the path /unload's does.
static bool load_should_stop(void *ud) {
    (void)ud;
    if (atomic_load(&SV.load_cancel)) return true;
    // A cancel by id (R10.12.3.3) counts as the owner leaving, under the same
    // rule: a live client queued behind keeps the wait and its place.
    bool cancelled = atomic_load(&SV.load_owner_cancelled);
    if (SV.load_owner == SOCK_INVALID ||
        (!cancelled && !sock_peer_closed(SV.load_owner)) ||
        queue_has_live_client())
        return false;
    fprintf(stderr, cancelled
            ? "swap: the request was cancelled and nobody is queued behind it; "
              "giving up the wait for VRAM\n"
            : "swap: the client left and nobody is queued behind it; "
              "giving up the wait for VRAM\n");
    atomic_store(&SV.load_cancel, 1);
    return true;
}

// swap_to results below 0: the name matched no registry entry (a caller
// typo — 400) vs the entry exists but its model failed to load (a broken
// model — 5xx) vs the load was discarded because /unload or shutdown arrived
// while it ran (nobody's fault — 503). Callers must tell them apart.
static bool request_model_matches(const char *want, const char *served) {
    if (!want || !*want) return true;
    if (served && !strcmp(want, served)) return true;
    // Local clients often address an attached single-model runner by a stable
    // engine tag rather than the GGUF basename. Keep those aliases explicit so
    // "gpt-4o" or any other arbitrary provider name is not silently accepted.
    // "clu" is the pre-rename spelling of "thane", kept so an old client
    // against a new runner still resolves.
    static const char *const aliases[] = { "runner", "default", "local", "test",
                                           "thane", "clu" };
    for (size_t i = 0; i < sizeof aliases / sizeof *aliases; i++)
        if (!strcmp(want, aliases[i])) return true;
    return false;
}

// resolve + load the requested model; returns entry index or SWAP_*
int swap_to(const char *want) { return swap_to_expect(want, NULL, SOCK_INVALID); }

bool request_expect_resident(sock_t fd, jv *req, resident_expect *ex) {
    memset(ex, 0, sizeof *ex);
    jv *e = jv_get(req, "expect_resident");
    if (!e || e->type == J_NULL) return true;
    if (e->type != J_OBJ) {
        send_error_detail(fd, 400, "expect_resident must be an object with "
                          "load_generation and/or model_sha256",
                          "expect_resident", "invalid_type");
        return false;
    }
    jv *g = jv_get(e, "load_generation");
    jv *h = jv_get(e, "model_sha256");
    if (g && g->type != J_NULL) {
        double v = g->type == J_NUM ? g->num : -1;
        if (v < 1 || v > 9e15 || v != (double)(unsigned long long)v) {
            send_error_detail(fd, 400, "expect_resident.load_generation must "
                              "be a positive integer", "expect_resident",
                              "invalid_value");
            return false;
        }
        ex->generation = (unsigned long long)v;
    }
    if (h && h->type != J_NULL) {
        const char *sv = h->type == J_STR ? h->str : NULL;
        bool hex = sv && strlen(sv) == 64;
        for (int i = 0; hex && i < 64; i++)
            hex = (sv[i] >= '0' && sv[i] <= '9') || (sv[i] >= 'a' && sv[i] <= 'f');
        if (!hex) {
            send_error_detail(fd, 400, "expect_resident.model_sha256 must be "
                              "64 lowercase hex digits", "expect_resident",
                              "invalid_value");
            return false;
        }
        memcpy(ex->sha256, sv, 65);
    }
    if (!ex->generation && !ex->sha256[0]) {
        send_error_detail(fd, 400, "expect_resident names nothing to expect: "
                          "give load_generation, model_sha256 or both",
                          "expect_resident", "invalid_value");
        return false;
    }
    ex->set = true;
    return true;
}

static int expect_verdict(const resident_expect *ex) {
    int v = provenance_expect(ex->generation, ex->sha256[0] ? ex->sha256 : NULL);
    return v == PROV_EXPECT_OK ? 0
         : v == PROV_EXPECT_UNKNOWN ? SWAP_EXPECT_UNKNOWN : SWAP_EXPECT_MISMATCH;
}

int single_model_expect(const resident_expect *ex) {
    return ex && ex->set ? expect_verdict(ex) : 0;
}

// engine_init installs the model's stop tokens as repeat-penalty exemptions in
// the slot's sampler. The base a request restores was captured before that,
// so a restore dropped them: the completion path carried them across by hand,
// and the session routes, which restored the base whole, ran without them and
// left the slot without them for every request after (R6.68.52). The base is
// taken here, after the engine, so it is what a request starts from.
bool slot_engine_init(slot_t *s) {
    if (!engine_init(&s->e, s->m, s->tok, &s->smp)) return false;
    s->smp_base = s->smp;
    return true;
}

int swap_to_expect(const char *want, const resident_expect *ex, sock_t owner) {
    int idx = 0; // default: first entry
    if (want && *want) {
        idx = -1;
        for (int i = 0; i < SV.n_reg; i++)
            if (!strcmp(SV.reg[i].name, want)) { idx = i; break; }
        if (idx < 0 && request_model_matches(want, SV.reg[0].name))
            idx = 0;
        if (idx < 0) return SWAP_UNKNOWN;
    }
    pthread_mutex_lock(&SV.swap_mu);
    // A request that says what it expects to find resident is served by that
    // model or refused, and a refusal leaves the lifecycle exactly as it was:
    // no load, no swap, and a pending unload stays pending. The check sits
    // under the lock every load, unload and swap takes, so a client that
    // looked at /health and then sent its request cannot have a reload slip
    // in between unnoticed: the generation it read is no longer the one here.
    if (ex && ex->set) {
        int v = resident_load() != idx || SV.loading ? SWAP_EXPECT_MISMATCH
                                                     : expect_verdict(ex);
        if (v) {
            pthread_mutex_unlock(&SV.swap_mu);
            return v;
        }
    }
    // A request supersedes any unload that was still pending: it is about to
    // (re)load a model on purpose.
    SV.pending_unload = false;
    if (resident_load() != idx) {
        unload_resident();
        // The load itself runs WITHOUT swap_mu: a multi-GB mmap+upload — or a
        // --wait-for-vram queue wait of minutes — must never hold the lock
        // /unload and shutdown need. While `loading` is set, the resident is
        // -1 and slot 0 has no model, so nothing else touches engine state;
        // the load builds into locals and installs under the lock at the end.
        SV.loading = true;
        SV.load_owner = owner;
        atomic_store(&SV.load_cancel, 0);
        pthread_mutex_unlock(&SV.swap_mu);

        fprintf(stderr, "swap: loading %s (%s)\n",
                SV.reg[idx].name, SV.reg[idx].path);
        model_t *m = calloc(1, sizeof(model_t));
        tokenizer *tok = calloc(1, sizeof(tokenizer));
        // the signatures before the load (R6.68.79): a file they refuse is
        // never read as a model
        oms_result osr;
        memset(&osr, 0, sizeof osr);
        bool sig_refused = !oms_check_model(SV.reg[idx].path, &SV.signing, &osr);
        // the --lora adapter stack comes back with every reload, under the same
        // trusted key (R1.2.3)
        int n_prov_loras = 0;
        const char *prov_paths[MODEL_MAX_LORAS] = {0};
        float prov_scales[MODEL_MAX_LORAS] = {0};
        oms_result prov_asigs[MODEL_MAX_LORAS];
        memset(prov_asigs, 0, sizeof prov_asigs);
        if (SV.mp.lora_path) {
            prov_paths[n_prov_loras] = SV.mp.lora_path;
            prov_scales[n_prov_loras] = SV.mp.lora_scale;
            n_prov_loras++;
            for (int li = 0; li < SV.mp.n_lora_extra && n_prov_loras < MODEL_MAX_LORAS; li++) {
                if (!SV.mp.lora_extra_paths[li]) continue;
                prov_paths[n_prov_loras] = SV.mp.lora_extra_paths[li];
                prov_scales[n_prov_loras] = SV.mp.lora_extra_scales[li];
                n_prov_loras++;
            }
        }
        if (!sig_refused && n_prov_loras > 0) {
            for (int li = 0; !sig_refused && li < n_prov_loras; li++) {
                oms_policy apol = { li == 0 ? SV.mp.lora_sig : NULL,
                                    SV.signing.pubkey_path, SV.signing.required };
                sig_refused = !oms_check_artifact(prov_paths[li], &apol,
                                                  "adapter", &prov_asigs[li]);
            }
        }
        bool model_ok = m && !sig_refused && model_load(m, SV.reg[idx].path, &SV.mp);
        bool tok_ok = model_ok && tok && tokenizer_init(tok, &m->gf);
        if (tok_ok && tok->n_repaired_ctrl_total > 0) {
            char rep_line[512];
            tok_format_repair_line(tok, rep_line, sizeof rep_line);
            if (rep_line[0]) fprintf(stderr, "%s\n", rep_line);
        }
        bool mtp_refused = model_ok && SV.single && SV.mp.mtp &&
                           !model_mtp_ready(m);
        if (mtp_refused)
            fprintf(stderr, "error: --mtp: reloaded target needs the CPU "
                            "path (rerun with --gpu off)\n");

        // Measured-envelope gate (slice 3b): a model that loads fine but whose
        // sidecar refuses this runtime is turned away per-request, so the server
        // keeps serving its other models -- NOT a process exit like the CLI's.
        // The sidecar read runs here, outside swap_mu, alongside the load.
        bool env_refused = false;
        char env_line[256] = "";
        int env_state = ENV_UNCLASSIFIED;
        if (model_ok && tok_ok) {
#ifdef __APPLE__
            const char *env_backend = m->gpu ? "metal" : "cpu";
#else
            const char *env_backend = m->gpu ? "cuda" : "cpu";
#endif
            if (!envelope_gate(SV.reg[idx].path, RUNNER_VERSION, env_backend,
                               SV.force_uncertified, env_line, sizeof env_line,
                               &env_state))
                env_refused = true;
            if (env_line[0]) fprintf(stderr, "%s\n", env_line);
        }

        pthread_mutex_lock(&SV.swap_mu);
        SV.loading = false;
        bool discard = SV.pending_unload || atomic_load(&SV.load_cancel);
        SV.pending_unload = false;
        if (!model_ok || !tok_ok || mtp_refused || discard || env_refused) {
            if (discard)
                fprintf(stderr, "swap: load of %s discarded (%s)\n",
                        SV.reg[idx].name, model_ok ? "unloaded while loading"
                                                   : "wait cancelled");
            else if (env_refused)
                fprintf(stderr, "swap: refused %s (outside its measured "
                        "envelope for this runtime)\n", SV.reg[idx].name);
            else
                fprintf(stderr, "swap: failed to load %s\n", SV.reg[idx].name);
            // tokenizer_init may have allocated buffers before failing (tok_ok
            // false); tokenizer_free is safe on a calloc'd/partial tokenizer and
            // frees them. Guard only against a NULL tok (calloc failure).
            if (tok) tokenizer_free(tok);
            if (model_ok) model_free(m);
            free(m); free(tok);
            pthread_mutex_unlock(&SV.swap_mu);
            return discard          ? SWAP_ABORTED
                 : sig_refused      ? SWAP_SIGNATURE_REFUSED
                 : (!model_ok || !tok_ok || mtp_refused) ? SWAP_LOAD_FAILED
                 : SWAP_ENVELOPE_REFUSED;
        }
        slot_t *s = &SV.slots[0];
        s->m = m;
        s->tok = tok;
        // A forced --chat-template has to survive the reload too. Without
        // this, serving one model with an override and then /unload-ing it
        // (or letting --ttl expire it) brought the model back under the
        // DETECTED template, silently, on the next request. The flag is
        // refused for a real swap set, so there is only ever one model whose
        // template this can be.
        s->tmpl = SV.reg[idx].tmpl =
            SV.tmpl_override >= 0
                ? SV.tmpl_override
                : template_detect(gguf_get_str(&s->m->gf,
                                               "tokenizer.chat_template", NULL),
                                  s->tok);
        template_bind_think_tags(s->tmpl, &s->m->think_open,
                                 &s->m->think_close);
        template_bind_tokenizer(s->tmpl, s->tok);
        template_bind_split_tags(s->tmpl, s->tok, s->m->think_open, &s->m->split_open,
                                 &s->m->split_close);
        // sampling defaults follow the model, so they are re-resolved on every
        // swap; rng state and the penalty exemptions carry across untouched
        char ident[256];
        sampler_ident(gguf_get_str(&s->m->gf, "general.name", NULL),
                      s->m->path, ident, sizeof(ident));
        // Same template-beats-name rule as the preload path in server.c: a
        // swapped-in model is identified by the template it ships, and only
        // falls back to its name when it ships none.
        int preset_tmpl = SV.tmpl_override >= 0
                        ? SV.tmpl_override
                        : template_detect(gguf_get_str(&s->m->gf,
                                          "tokenizer.chat_template", NULL), NULL);
        sampler_file sfile;
        model_sampling_file(&s->m->gf, &sfile);
        const sampler_preset *sp =
            sampler_resolve_file(&s->smp, s->m->arch, ident, preset_tmpl,
                                 &sfile, &SV.ov);
        SV.preset_name = sp->name;
        char sdesc[256];
        sampler_describe(&s->smp, sp, sdesc, sizeof(sdesc));
        fprintf(stderr, "sampling: %s\n", sdesc);
        {
            char fdesc[160];
            sampler_file_describe(&sfile, fdesc, sizeof fdesc);
            if (fdesc[0]) fprintf(stderr, "sampling: %s\n", fdesc);
        }
        if (!slot_engine_init(s)) {
            // mirror the failed-load cleanup: leave the slot empty and the
            // resident unchanged rather than committing a half-built engine
            fprintf(stderr, "swap: out of memory initializing engine for %s\n",
                    SV.reg[idx].name);
            model_free(s->m); free(s->m); s->m = NULL;
            tokenizer_free(s->tok); free(s->tok); s->tok = NULL;
            pthread_mutex_unlock(&SV.swap_mu);
            return SWAP_LOAD_FAILED;
        }
        prefix_cache_fit_model(s->m);   // R4.26.13: the swapped-in model's own entry
        s->e.ignore_eos = SV.ignore_eos;
        if (SV.single && SV.mp.mtp) {
            // engine_init resets execution flags. The head is reloaded by
            // model_load, but it must also be reattached to the new engine.
            s->e.mtp_on = true;
            s->e.draft_k = SV.draft_k;
        }
        context_store(s->m->n_ctx);
        if (SV.single && !SV.draft && SV.draft_path) {
            // /unload freed the draft with the target; a draft configured at
            // startup comes back with the reload rather than staying silently
            // disabled. spec_draft_load re-runs the same gates and VRAM
            // claim the startup load did (model_free released that claim).
            SV.draft = spec_draft_load(SV.draft_path, s->m, &SV.mp);
        }
        if (SV.single && SV.draft) {
            // engine_init memsets the engine; the draft (own KV, own pool)
            // survives target unload/reload and is re-attached here
            s->e.dm = SV.draft;
            s->e.draft_k = SV.draft_k;
        }
        if (SV.single && SV.draft_source && !strcmp(SV.draft_source, "lookup")) {
            // The lookup has no weights to reload, but engine_init cleared
            // its flag along with the target's previous execution state. The
            // swapped-in model must be able to verify drafts, as --serve's
            // startup gate requires (model_spec_verify_ok: never
            // inkling2_loop); one that cannot decodes plainly.
            if (model_spec_verify_ok(s->m)) {
                s->e.lookup_on = true;
                s->e.draft_k = SV.draft_k;
            } else {
                fprintf(stderr, "note: --draft-source lookup: %s cannot verify drafts; it decodes "
                                "without the lookup\n", SV.reg[idx].path);
            }
        }
        provenance_note_load(&(provenance_load){
            .model_path = SV.reg[idx].path,
            .signature = &osr,
            .n_adapters = n_prov_loras,
            .adapter_paths = prov_paths,
            .adapter_scales = prov_scales,
            .adapter_signatures = prov_asigs,
            .envelope_state = env_state, .envelope_detail = env_line });
        resident_store(idx);
    }
    SV.model_name = SV.reg[idx].name;
    pthread_mutex_unlock(&SV.swap_mu);
    return idx;
}

int request_adapter(jv *req) {
    jv *mv = jv_get(req, "model");
    if (SV.n_adapters == 0 || !mv || mv->type != J_STR) return -1;
    char *colon = strrchr(mv->str, ':');
    if (!colon || colon == mv->str) return -1;
    // a served name that itself contains a colon is a model, not a route
    for (int i = 0; i < SV.n_reg; i++)
        if (!strcmp(SV.reg[i].name, mv->str)) return -1;
    for (int i = 0; i < SV.n_adapters; i++)
        if (!strcmp(SV.adapters[i].name, colon + 1)) {
            *colon = 0;   // the base is validated as any request's model is
            return i;
        }
    return -1;
}

bool slot_use_adapter(slot_t *s, int idx, sock_t fd) {
    if (SV.n_adapters == 0 || !s->m) return true;
    uint64_t before = s->m->lora_id;
    const lora_set *want_set = idx >= 0 ? SV.adapters[idx].set : NULL;
    uint64_t want_id = want_set ? model_lora_set_id(want_set) : 0;
    bool lock_dev = s->m->gpu != NULL && want_id != before;
    if (lock_dev) sched_prefill_begin();
    bool ok = model_lora_use(s->m, want_set);
    if (lock_dev) sched_prefill_end();
    if (s->m->lora_id != before) {
        // Reconcile slot tag and drop any KV rows computed under the prior
        // adapter even if a non-transactional backend dropped to bare on !ok.
        if (ok) {
            s->adapter = idx;
        } else if (s->m->lora_id == 0) {
            s->adapter = -1;
        } else {
            s->adapter = -1;
            for (int i = 0; i < SV.n_adapters; i++) {
                if (SV.adapters[i].set && model_lora_set_id(SV.adapters[i].set) == s->m->lora_id) {
                    s->adapter = i;
                    break;
                }
            }
        }
        engine_refresh_identity(&s->e);
        engine_reset(&s->e);
    } else if (ok) {
        s->adapter = idx;
    }
    if (!ok) {
        send_error(fd, 500, "cannot install the requested adapter on this "
                            "slot (see server log)");
        return false;
    }
    return true;
}

bool validate_single_model_request(sock_t fd, jv *req) {
    const char *want = jv_str(jv_get(req, "model"), NULL);
    if (request_model_matches(want, SV.model_name)) return true;
    send_error_detail(fd, 404, "unknown model (see /v1/models)",
                      "model", "model_not_found");
    return false;
}

// The one place --serve is ever idle between requests: this is the "safe
// point" the cooperative-yield primitive means when it says a holder polls
// "at a safe boundary". Nothing here forces anything — it is a plain read of
// a sentinel file, opt-in via --yield-on-request, and it takes exactly the
// same path this loop already uses for --ttl: unload_resident() cleanly
// releases the vram_lease (model_free -> vram_release), same as an idle
// timeout or a POST /unload would.
static void *ttl_reaper(void *arg) {
    (void)arg;
    // RUNNER_TTL_POLL_S: how often the idle check runs. 5 s is the shipped
    // cadence (a --ttl expires within 5 s of falling due); the knob exists
    // so a test that waits for an expiry does not spend 5 s per reload on
    // this sleep -- 32 such tests were 3.8 of make test's 4.5 pytest minutes.
    double poll = env_f64("RUNNER_TTL_POLL_S", 0.05, 3600.0, 5.0);
    while (!atomic_load(&SV.shutdown)) {
        // The poll is slept in slices of at most 100 ms, each checking for a
        // stop: shutdown joins this thread, so one whole-poll sleep held
        // every stop (SIGTERM, Ctrl-C, the end of a test) for up to 5 s.
        // Thirty root tests paid exactly that, 152 s of a 449 s pytest run
        // (2026-10-13); users paid it on every Ctrl-C.
        for (double slept = 0; slept < poll && !atomic_load(&SV.shutdown); slept += 0.1) {
            double step = poll - slept < 0.1 ? poll - slept : 0.1;
            struct timespec ts = { (time_t)step, (long)((step - (double)(time_t)step) * 1e9) };
            nanosleep(&ts, NULL);
        }
        if (atomic_load(&SV.shutdown)) break;
        if (resident_load() < 0 || atomic_load(&SV.active_requests)) continue;
        if (pthread_mutex_trylock(&SV.swap_mu) != 0) continue;
        int idx = resident_load();
        int ttl = SV.ttl;
        if (ttl > 0 && idx >= 0 && !atomic_load(&SV.active_requests) &&
            now_s() - SV.last_used > ttl) {
            // the draft's weights and KV are idle memory too, and swap_to
            // brings it back from draft_path with the target, exactly as
            // after POST /unload; leaving it mapped here kept the old
            // allocation alive across a TTL expiry (drafting still worked
            // after the draft file was deleted)
            unload_draft();
            unload_resident();
        } else if (SV.mp.yield_on_request && idx >= 0 &&
                   !atomic_load(&SV.active_requests)) {
            slot_t *s = &SV.slots[0];
            if (s->m && s->m->vram && vram_yield_requested(s->m->vram)) {
                fprintf(stderr,
                        "swap: releasing %s at idle — VRAM yield requested\n",
                        SV.reg[idx].name);
                // Clear before unload_resident() frees the lease: after that
                // the (gpu, pid) pair could be reused by whatever this
                // process loads next, and a stale sentinel would yield it
                // right back out again on the very next idle poll.
                vram_yield_clear(s->m->vram);
                unload_draft();
                unload_resident();
            }
        }
        pthread_mutex_unlock(&SV.swap_mu);
    }
    return NULL;
}

static bool start_reaper(void) {
    bool ok = pthread_create(&SV.reaper_th, NULL, ttl_reaper, NULL) == 0;
    SV.reaper_started = ok;
    if (!ok) fprintf(stderr, "error: cannot start model TTL reaper\n");
    return ok;
}

bool init_swap_runtime(const model_params *mp, int n_threads, int ttl) {
    SV.ttl = ttl;
    SV.mp = *mp;
    SV.mp.verbose = false;
    SV.mp.n_threads = n_threads;
    // swap loads run without swap_mu; /unload, shutdown and a client that has
    // gone stop a queued --wait-for-vram wait through this
    static const vram_cancel stop = { load_should_stop, NULL };
    SV.mp.load_cancel = &stop;
    if (pthread_mutex_init(&SV.swap_mu, NULL) != 0) {
        fprintf(stderr, "error: cannot initialize model swap mutex\n");
        return false;
    }
    if (!start_reaper()) {
        pthread_mutex_destroy(&SV.swap_mu);
        return false;
    }
    SV.swap_ready = true;
    return true;
}

// Admission. The queue is the server's backpressure: past its limit a client
// is told it was shed rather than having its connection dropped silently,
// because "503, retry" is something an agent runtime can act on and an
// unexplained EOF is not.
// Prefer waking an empty parked slot (e.pos == 0) before evicting a warm slot's
// in-memory KV/recurrent state, rotating round-robin across SV.n_slots so
// sequential multi-user chats populate idle --parallel N slots first.
static void wake_next_parked_slot_locked(void) {
    if (!SV.slots || SV.n_slots <= 0) return;
    int start = SV.q.wake_rr;
    if (start < 0 || start >= SV.n_slots) start = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int k = 0; k < SV.n_slots; k++) {
            int i = (start + k) % SV.n_slots;
            slot_t *sl = &SV.slots[i];
            if (!sl->parked || sl->has_handoff) continue;
            if (pass == 0 && sl->e.pos != 0) continue;
            sl->parked = false;
            sl->woken_q = true;
            SV.q.wake_rr = (i + 1) % SV.n_slots;
            pthread_cond_signal(&sl->wake_cv);
            return;
        }
    }
}

// True when a returning warm slot (e.pos > 0, not explicitly woken for SV.q)
// should yield the queued connection(s) to empty (e.pos == 0) peer slots that
// are already waking or parked. Prevents a fast-returning warm slot from
// racing ahead of a just-signaled empty slot and wiping its own warm KV cache.
static bool warm_slot_yields_to_empty_locked(const slot_t *s) {
    if (!s || s->e.pos <= 0 || s->woken_q || !SV.slots || SV.n_slots <= 1)
        return false;
    int empty_woken = 0;
    for (int i = 0; i < SV.n_slots; i++) {
        const slot_t *p = &SV.slots[i];
        if (p != s && p->woken_q && !p->has_handoff && p->e.pos == 0)
            empty_woken++;
    }
    while (SV.q.count > empty_woken) {
        bool has_empty_parked = false;
        for (int i = 0; i < SV.n_slots; i++) {
            const slot_t *p = &SV.slots[i];
            if (p != s && p->parked && !p->has_handoff && p->e.pos == 0) {
                has_empty_parked = true;
                break;
            }
        }
        if (!has_empty_parked) break;
        wake_next_parked_slot_locked();
        empty_woken++;
    }
    return SV.q.count <= empty_woken;
}

void q_push(sock_t fd) {
    bool room = false;
    // A worker awakened for the previous connection may not have run before
    // accept() returns the next one. Give that handoff a few scheduler ticks;
    // otherwise an idle slot's first request transiently fills the queue and
    // the following request is shed even though it should be the one queued.
    for (int retry = 0; retry < 10; retry++) {
        pthread_mutex_lock(&SV.q.mu);
        room = SV.q.count < SV.q.limit;
        if (room) break;
        pthread_mutex_unlock(&SV.q.mu);
        plat_sleep_ms(1);
    }
    if (!room) pthread_mutex_lock(&SV.q.mu);
    if (room) {
        SV.q.fds[SV.q.tail] = fd;
        SV.q.at[SV.q.tail] = now_s();
        SV.q.tail = (SV.q.tail + 1) % (int)(sizeof(SV.q.fds) / sizeof(sock_t));
        SV.q.count++;
        wake_next_parked_slot_locked();
        pthread_cond_signal(&SV.q.cv);
    }
    pthread_mutex_unlock(&SV.q.mu);
    if (!room) {
        send_error(fd, 503, "server queue full");
        sock_close_drained(fd);   // the request is unread: FIN, not RST
    }
}

sock_t q_pop(double *waited) {
    pthread_mutex_lock(&SV.q.mu);
    while (SV.q.count == 0 && !SV.q.shutdown)
        pthread_cond_wait(&SV.q.cv, &SV.q.mu);
    sock_t fd = SOCK_INVALID;
    if (waited) *waited = 0;
    if (SV.q.count > 0) {
        fd = SV.q.fds[SV.q.head];
        if (waited) *waited = now_s() - SV.q.at[SV.q.head];
        SV.q.head = (SV.q.head + 1) % (int)(sizeof(SV.q.fds) / sizeof(sock_t));
        SV.q.count--;
    }
    pthread_mutex_unlock(&SV.q.mu);
    return fd;
}

sock_t q_pop_slot(slot_t *s, double *waited, slot_handoff *hout, bool *got_handoff) {
    if (waited) *waited = 0;
    if (got_handoff) *got_handoff = false;
    if (!s || !s->wake_ready) return q_pop(waited);
    pthread_mutex_lock(&SV.q.mu);
    s->draining = false;
    s->finishing = false;
    for (;;) {
        if (s->has_handoff) {
            if (hout) *hout = s->handoff;
            memset(&s->handoff, 0, sizeof s->handoff);
            s->handoff.fd = SOCK_INVALID;
            s->has_handoff = false;
            s->parked = false;
            s->woken_q = false;
            if (SV.q.count > 0) wake_next_parked_slot_locked();
            pthread_mutex_unlock(&SV.q.mu);
            if (got_handoff) *got_handoff = true;
            return hout ? hout->fd : SOCK_INVALID;
        }
        if (SV.q.count > 0 && !warm_slot_yields_to_empty_locked(s)) {
            sock_t fd = SV.q.fds[SV.q.head];
            if (waited) *waited = now_s() - SV.q.at[SV.q.head];
            SV.q.head = (SV.q.head + 1) % (int)(sizeof(SV.q.fds) / sizeof(sock_t));
            SV.q.count--;
            s->parked = false;
            s->woken_q = false;
            if (SV.q.count > 0) wake_next_parked_slot_locked();
            pthread_mutex_unlock(&SV.q.mu);
            return fd;
        }
        if (SV.q.shutdown) {
            s->parked = false;
            s->woken_q = false;
            pthread_mutex_unlock(&SV.q.mu);
            return SOCK_INVALID;
        }
        s->parked = true;
        pthread_cond_wait(&s->wake_cv, &SV.q.mu);
    }
}

void queue_shutdown(void) {
    sock_t pending[512];
    int n = 0;
    int n_slots = SV.slots && SV.n_slots > 0 ? SV.n_slots : 0;
    slot_handoff *dropped = n_slots > 0 ? calloc((size_t)n_slots, sizeof *dropped) : NULL;
    int n_dropped = 0;
    pthread_mutex_lock(&SV.q.mu);
    SV.q.shutdown = true;
    while (SV.q.count > 0) {
        pending[n++] = SV.q.fds[SV.q.head];
        SV.q.head = (SV.q.head + 1) % (int)(sizeof(SV.q.fds) / sizeof(sock_t));
        SV.q.count--;
    }
    if (SV.slots) {
        for (int i = 0; i < SV.n_slots; i++) {
            if (SV.slots[i].has_handoff && dropped) {
                dropped[n_dropped++] = SV.slots[i].handoff;
                memset(&SV.slots[i].handoff, 0, sizeof SV.slots[i].handoff);
                SV.slots[i].handoff.fd = SOCK_INVALID;
                SV.slots[i].has_handoff = false;
            }
            SV.slots[i].parked = false;
            SV.slots[i].woken_q = false;
            SV.slots[i].draining = false;
            SV.slots[i].finishing = false;
            if (SV.slots[i].wake_ready)
                pthread_cond_broadcast(&SV.slots[i].wake_cv);
        }
    }
    pthread_cond_broadcast(&SV.q.cv);
    pthread_mutex_unlock(&SV.q.mu);
    for (int i = 0; i < n; i++) {
        send_error(pending[i], 503, "server shutting down");
        sock_close_drained(pending[i]);
    }
    for (int i = 0; i < n_dropped; i++) {
        jv_free(dropped[i].req);
        free(dropped[i].body);
        if (dropped[i].fd != SOCK_INVALID) {
            send_error(dropped[i].fd, 503, "server shutting down");
            sock_close_drained(dropped[i].fd);
        }
    }
    free(dropped);
}
