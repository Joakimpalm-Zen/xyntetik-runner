// Internal Stage 2a gate: exact bytes against the ordinary solo route, not
// a provider-accuracy test. The absolute contract is equality (zero differing
// bytes), including the rejected physical rows, not just matching argmaxes.
// Reuse one instance and restore the initial physical image: unused CUDA
// ring bytes need not be initialized alike in two allocations.
#include "runner.h"
#include "inkling2_model.h"
#include "inkling2.h"
#include "compat.h"
#include "test_stdout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH = 8, FOLLOW = 16, WARM = 14, GOLD = 256, CODE = 4096 };

static size_t diffs(const void *aa, const void *bb, size_t bytes) {
    if (!memcmp(aa, bb, bytes)) return 0;
    const unsigned char *a = aa, *b = bb;
    size_t count = 0;
    for (size_t i = 0; i < bytes; i++) count += a[i] != b[i];
    return count;
}

static int argmax(const float *p, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[b]) b = i;
    return b;
}

static bool load(model_t *m, const char *path, bool cpu, bool oracle, bool q8) {
    model_params p = {0};
    p.gpu_mode = cpu ? GPU_OFF : GPU_AUTO;
    p.n_ctx = oracle ? 4608 : 64;
    p.n_batch = oracle ? 64 : WIDTH;
    p.n_threads = oracle ? 8 : 2;
    p.kv_q8 = q8;
    if (!model_load(m, path, &p)) return false;
    const void *shape = NULL, *weights = NULL;
    if (!m->ink2 || model_spec_verify_ok(m) || !model_inkling2_verify_enable(m) ||
        !model_spec_verify_ok(m) || model_inkling2_cuda(m) == cpu || m->kv_q8 != q8 ||
        !model_inkling2_parts(m, &shape, &weights) || ((const ink2_shape *)shape)->n_app != 48 ||
        (!oracle && ((const ink2_shape *)shape)->window != 8)) {
        fprintf(stderr, "FAIL: requested verify, device or KV route not engaged\n");
        model_free(m);
        return false;
    }
    return true;
}

static bool identity(model_t *m, bool cpu, bool per_op) {
    const size_t state = model_inkling2_test_state_bytes(m), row = sizeof(float) * (size_t)m->n_vocab;
    unsigned char *images = state ? malloc(state * (WIDTH + FOLLOW + 1)) : NULL;
    unsigned char *actual = state ? malloc(state) : NULL;
    unsigned char *logits = malloc(row * (WIDTH + FOLLOW));
    unsigned char *draft_logits = malloc(row * WIDTH);
    int32_t prefix[WARM], gold[WIDTH + FOLLOW], draft[WIDTH];
    bool ok = false;
    if (!images || !actual || !logits || !draft_logits) goto done;
    inkling2_fit fit_before, fit_after;
    if (!model_inkling2_fit(m, &fit_before)) goto done;
    // Tiny fixture window 8, -b 8 gives 15 physical sliding rows. Start
    // at 14 so multi-row verifies cross both KV and conv wrap/compact edges.
    for (int i = 0; i < WARM; i++) prefix[i] = (i * 37) % m->n_vocab;
    for (int i = 0; i < WIDTH + FOLLOW; i++)
        gold[i] = i == 0 ? 0 : i == 1 ? m->n_vocab - 1 : (i * 41 + 11) % m->n_vocab;
    // A turn mark must survive a different reply while the prefix remains
    // resident. Compare the next row with a fresh continuation.
    if (!model_forward_batch(m, prefix, 4, 0, true) || !model_forward(m, gold[0], 4)) goto done;
    memcpy(logits, m->logits, row);
    if (!model_forward_batch(m, prefix, 4, 0, true) || !model_recurrent_mark(m, 4) ||
        !model_forward_batch(m, gold + 1, 6, 4, true) || model_recurrent_mark_pos(m) != 4 ||
        !model_recurrent_restore_mark(m) || !model_forward(m, gold[0], 4) ||
        memcmp(logits, m->logits, row)) {
        fprintf(stderr, "FAIL: Inkling turn mark did not resume the prefix exactly\n");
        goto done;
    }
    // Row zero is needed to resume at four. Advancing past the fifteen
    // resident rows evicts it on both a compacting buffer and a ring.
    if (!model_forward_batch(m, gold, 12, 5, true) || model_recurrent_restore_mark(m) ||
        model_recurrent_mark_pos(m) >= 0) {
        fprintf(stderr, "FAIL: Inkling resumed an evicted turn boundary\n");
        goto done;
    }
    if (!model_forward_batch(m, prefix, WARM, 0, true) ||
        !model_inkling2_test_state(m, images, state, false)) goto done;
    const long step0 = model_inkling2_cuda_step_calls(m);
    const long prompt0 = model_inkling2_cuda_prompt_calls(m);
    const long block0 = model_inkling2_cuda_block_calls(m);
    for (int i = 0; i < WIDTH + FOLLOW; i++) {
        float *lg = model_forward(m, gold[i], WARM + i);
        if (!lg || !model_inkling2_test_state(m, images + (size_t)(i + 1) * state, state, false)) goto done;
        memcpy(logits + (size_t)i * row, lg, row);
    }
    if (!cpu && (prompt0 <= 0 ||
        (per_op ? step0 != -1 || model_inkling2_cuda_block_calls(m) - block0 != 48 * (WIDTH + FOLLOW)
                : step0 < 0 || model_inkling2_cuda_step_calls(m) - step0 != WIDTH + FOLLOW))) {
        fprintf(stderr, "FAIL: synthetic CUDA gate did not take the requested solo route and resident prompt\n");
        goto done;
    }
    if (!model_inkling2_test_state(m, images, state, true) ||
        model_forward_verify(m, gold, 0, WARM) || model_forward_verify(m, gold, 9, WARM) ||
        model_forward_verify(m, gold, 1, WARM - 1) || model_forward_verify(m, gold, 1, m->n_ctx)) goto done;

    size_t dev_counted = 0, dev_held = 0;
    unsigned long grows = gpu_ink2_test_grow_count();
    if (!cpu && !model_inkling2_cuda_test_buffers(m, &dev_counted, &dev_held)) goto done;
    int cases = 0, rows = 0, followed = 0;
    // Every width and every acceptance count. Rejected draft ids differ
    // from the clean continuation; even before those slots are overwritten,
    // the entire physical state must already agree.
    for (int w = 1; w <= WIDTH; w++) for (int a = 0; a <= w; a++) {
        if (!model_inkling2_test_state(m, images, state, true)) goto done;
        for (int i = 0; i < w; i++) {
            draft[i] = i < a ? gold[i] : (gold[i] + 1) % m->n_vocab;
            float *lg = model_forward(m, draft[i], WARM + i);
            if (!lg) goto done;
            memcpy(draft_logits + (size_t)i * row, lg, row);
        }
        if (!model_inkling2_test_state(m, images, state, true) ||
            !model_forward_verify(m, draft, w, WARM)) goto done;
        if (model_inkling2_verify_journal_bytes(m) >= state) {
            fprintf(stderr, "FAIL: journal copied the complete context\n");
            goto done;
        }
        // Even rejected verify rows must match the same draft stream's
        // sequential steps, before any rollback or refold.
        for (int i = 0; i < w; i++) {
            float *lg = model_spec_row_logits(m, i);
            if (!lg || memcmp(lg, draft_logits + (size_t)i * row, row)) {
                fprintf(stderr, "FAIL: logits w=%d a=%d row=%d\n", w, a, i);
                goto done;
            }
            rows++;
        }
        if (model_inkling2_verify_commit(m, -1) || model_inkling2_verify_commit(m, w + 1) ||
            model_forward_verify(m, draft, w, WARM) || model_forward(m, gold[0], WARM)) {
            fprintf(stderr, "FAIL: transaction accepted an invalid commit or overlapping forward\n");
            goto done;
        }
        if (!model_inkling2_verify_commit(m, a) || model_inkling2_verify_commit(m, a) ||
            !model_inkling2_test_state(m, actual, state, false) ||
            memcmp(actual, images + (size_t)a * state, state)) {
            fprintf(stderr, "FAIL: rollback w=%d a=%d (physical state)\n", w, a);
            goto done;
        }
        for (int i = a; i < a + FOLLOW; i++) {
            float *lg = model_forward(m, gold[i], WARM + i);
            if (!lg || memcmp(lg, logits + (size_t)i * row, row) ||
                !model_inkling2_test_state(m, actual, state, false) ||
                memcmp(actual, images + (size_t)(i + 1) * state, state)) {
                fprintf(stderr, "FAIL: follow-up w=%d a=%d row=%d\n", w, a, i - a);
                goto done;
            }
            followed++;
        }
        cases++;
    }
    // Another transaction after multiple sliding compactions/wraps, with
    // nonzero host k0 on the CPU. A full reject must still restore all bytes.
    unsigned char *later = images + (size_t)(WIDTH + FOLLOW) * state;
    if (!model_inkling2_test_state(m, later, state, true) ||
        !model_forward_verify(m, gold, WIDTH, WARM + WIDTH + FOLLOW) ||
        !model_inkling2_verify_commit(m, 0) ||
        !model_inkling2_test_state(m, actual, state, false) || memcmp(actual, later, state)) goto done;
    // Negative control: omit the intended full rejection by committing
    // the speculative rows instead. The same comparator must detect the
    // dirty cache/history/cursor image before any next token can heal it.
    if (!model_inkling2_test_state(m, images, state, true) ||
        !model_forward_verify(m, gold, WIDTH, WARM) ||
        !model_inkling2_verify_commit(m, WIDTH) ||
        !model_inkling2_test_state(m, actual, state, false) || !memcmp(actual, images, state)) {
        fprintf(stderr, "FAIL: negative control did not detect missing rollback\n");
        goto done;
    }
    // Also corrupt exactly one physical cache byte with cursors unchanged,
    // through the test-only whole-state instrument after a valid rollback.
    if (!model_inkling2_test_state(m, images, state, true) ||
        !model_forward_verify(m, gold, WIDTH, WARM) ||
        !model_inkling2_verify_commit(m, 0) ||
        !model_inkling2_test_state(m, actual, state, false) || memcmp(actual, images, state)) goto done;
    actual[state - 1] ^= 1;
    if (!model_inkling2_test_state(m, actual, state, true) ||
        !model_inkling2_test_state(m, actual, state, false) ||
        diffs(actual, images, state) != 1 ||
        !model_inkling2_test_state(m, images, state, true)) {
        fprintf(stderr, "FAIL: negative control did not detect one corrupt cache byte\n");
        goto done;
    }
    if (!cpu && model_inkling2_cuda_prompt_calls(m) <= prompt0) {
        fprintf(stderr, "FAIL: CUDA verify never ran the resident prompt\n");
        goto done;
    }
    if (!model_inkling2_fit(m, &fit_after) ||
        fit_after.cache != fit_before.cache + model_inkling2_verify_journal_bytes(m)) {
        fprintf(stderr, "FAIL: host journal bytes not accounted\n");
        goto done;
    }
    if (!cpu) {
        size_t counted = 0, held = 0;
        if (!model_inkling2_cuda_test_buffers(m, &counted, &held) || counted != dev_counted ||
            held != dev_held || gpu_ink2_test_grow_count() != grows) {
            fprintf(stderr, "FAIL: verification grew device buffers\n");
            goto done;
        }
#ifdef RUNNER_GPU_METAL
        if (!per_op && model_inkling2_verify_fast_commits(m) != 28) {
            fprintf(stderr, "FAIL: expected 28 O(1) Metal partial verify commits, got %lu\n",
                    model_inkling2_verify_fast_commits(m));
            goto done;
        }
#endif
    }
    printf("ok (%s %s): %d accept cases, %d verify rows, %d follow-up rows, %zu state bytes, "
           "%zu journal bytes, 0 diffs; missing rollback and corrupt byte detected\n",
           cpu ? "cpu" : per_op ? "cuda-per-op" : "cuda-resident", m->kv_q8 ? "q8" : "f32", cases, rows, followed, state,
           model_inkling2_verify_journal_bytes(m));
    ok = cases == 44 && rows == 240 && followed == 44 * FOLLOW;
done:
    free(images); free(actual); free(logits); free(draft_logits);
    return ok;
}

static bool code_prefix(model_t *m, int32_t *ids) {
    static const char code[] =
        "static int lower_bound(const int *a, int n, int key) {\n"
        "    int lo = 0, hi = n;\n"
        "    while (lo < hi) {\n"
        "        int mid = lo + (hi - lo) / 2;\n"
        "        if (a[mid] < key) lo = mid + 1;\n"
        "        else hi = mid;\n"
        "    }\n"
        "    return lo;\n"
        "}\n";
    const size_t len = strlen(code), count = 512;
    char *text = malloc(len * count + 1);
    if (!text) return false;
    for (size_t i = 0; i < count; i++) memcpy(text + i * len, code, len);
    text[len * count] = '\0';
    tokenizer tk;
    bool ok = tokenizer_init(&tk, &m->gf);
    if (ok) {
        ok = tok_encode(&tk, text, ids, CODE, true, false) == CODE;
        tokenizer_free(&tk);
    }
    free(text);
    return ok;
}

static bool oracle(model_t *m) {
    const size_t state = model_inkling2_test_state_bytes(m), row = sizeof(float) * (size_t)m->n_vocab;
    unsigned char *start = state ? malloc(state) : NULL, *end = state ? malloc(state) : NULL;
    unsigned char *logits = malloc(row * GOLD);
    int32_t prefix[CODE], gold[GOLD];
    bool ok = false;
    if (!start || !end || !logits || !code_prefix(m, prefix)) goto done;
    printf("probe: ctx=%d batch=%d warm=%d golden=%d kv=%s route=%s prompt_width=%d\n",
           m->n_ctx, m->n_batch, CODE, GOLD, m->kv_q8 ? "q8" : "f32",
           model_inkling2_route_detail(m), model_inkling2_cuda_prompt_width(m));
    float *lg = model_forward_batch(m, prefix, CODE, 0, true);
    if (!lg || !model_inkling2_test_state(m, start, state, false)) goto done;
    long step0 = model_inkling2_cuda_step_calls(m), prompt0 = model_inkling2_cuda_prompt_calls(m);
    long block0 = model_inkling2_cuda_block_calls(m);
    // Golden tokens generated once by actual T1 steps. D=0: the verify
    // consumes precisely this stream, and pays for no draft generation.
    double t1 = 0, v8 = 0;
    for (int i = 0; i < GOLD; i++) {
        gold[i] = argmax(lg, m->n_vocab);
        const double t = plat_now();
        lg = model_forward(m, gold[i], CODE + i);
        t1 += plat_now() - t;
        if (!lg) goto done;
        memcpy(logits + (size_t)i * row, lg, row);
    }
    long steps = model_inkling2_cuda_step_calls(m) - step0;
    long blocks = model_inkling2_cuda_block_calls(m) - block0;
    if (!model_inkling2_test_state(m, end, state, false) ||
        !model_inkling2_test_state(m, start, state, true)) goto done;
    size_t logit_diff = 0;
    for (int i = 0; i < GOLD; i += WIDTH) {
        float *rows[WIDTH];
        const double t = plat_now();
        if (!model_forward_verify(m, gold + i, WIDTH, CODE + i)) goto done;
        for (int j = 0; j < WIDTH; j++) rows[j] = model_spec_row_logits(m, j);
        if (!model_inkling2_verify_commit(m, WIDTH)) goto done;
        v8 += plat_now() - t;
        // Read the actual retained rows outside the timing. The transaction
        // has committed; its retained storage lives until the next forward.
        for (int j = 0; j < WIDTH; j++) {
            if (!rows[j]) goto done;
            logit_diff += diffs(rows[j], logits + (size_t)(i + j) * row, row);
        }
    }
    if (!model_inkling2_test_state(m, start, state, false) || t1 <= 0 || v8 <= 0) goto done;
    size_t state_diff = diffs(start, end, state);
    long prompts = model_inkling2_cuda_prompt_calls(m) - prompt0;
    const double t1_ms = 1000 * t1 / GOLD, v8_ms = 1000 * v8 / (GOLD / WIDTH), ratio = v8_ms / t1_ms;
    const bool device_t1 = steps == GOLD || (step0 == -1 && blocks == 48 * GOLD);
    ok = !logit_diff && !state_diff && ratio <= 5.93 && device_t1 && prompts >= GOLD / WIDTH;
    printf("T1=%.6f ms/tok V8=%.6f ms/8-tok verify V8/T1=%.6f (limit 5.93)\n", t1_ms, v8_ms, ratio);
    printf("logit_byte_diffs=%zu state_byte_diffs=%zu state_bytes=%zu journal_bytes=%zu steps=%ld T1_device_blocks=%ld verify_prompts=%ld\n",
           logit_diff, state_diff, state, model_inkling2_verify_journal_bytes(m), steps, blocks, prompts);
    printf("%s: oracle D=0, %d tokens, width %d\n", ok ? "PASS" : "KILL", GOLD, WIDTH);
done:
    free(start); free(end); free(logits);
    return ok;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc != 4 || (strcmp(argv[2], "cpu") && strcmp(argv[2], "cuda") && strcmp(argv[2], "cuda-op") && strcmp(argv[2], "oracle")) ||
        (strcmp(argv[3], "q8") && strcmp(argv[3], "f32"))) {
        fprintf(stderr, "usage: %s MODEL cpu|cuda|cuda-op|oracle f32|q8\n", argv[0]);
        return 2;
    }
    bool cpu = !strcmp(argv[2], "cpu"), probe = !strcmp(argv[2], "oracle"), q8 = !strcmp(argv[3], "q8");
    f16_init();
    model_t m;
    if (!load(&m, argv[1], cpu, probe, q8)) return 1;
    bool ok = probe ? oracle(&m) : identity(&m, cpu, !strcmp(argv[2], "cuda-op"));
    model_free(&m);
    if (!ok) fprintf(stderr, "FAIL: Inkling verify gate\n");
    return !ok;
}
