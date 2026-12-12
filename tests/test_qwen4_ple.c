/* A PLE fold can switch between single steps and the original tiled route.
 * Compare the retained branch to a sequence that never saw the drafts.
 */
#include "model.h"
#include "gpu.h"
#include "quants.h"
#include "test_stdout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool same_logits(const model_t *m, const float *a, const float *b) {
    return a && b && !memcmp(a, b, sizeof(float) * (size_t)m->n_vocab);
}

static bool same_fold(model_t *a, model_t *b, void *as, void *bs, size_t bytes) {
    return model_recurrent_blob_save(a, as) && model_recurrent_blob_save(b, bs) &&
           !memcmp(as, bs, bytes);
}

static bool eos_anchor(model_t *m) {
    size_t ed = (size_t)m->ple4_n_heads * m->ple4_head_dim;
    size_t width = m->n_embd + ed;
    float *frames = malloc(2 * sizeof(float) * width);
    if (!frames) return false;
    m->ple4_prev[0] = 17;
    m->ple4_prev[1] = m->ple4_eos;
    model_ple4_stage(m, 42, 2, frames);
    m->ple4_prev[0] = 99;
    model_ple4_stage(m, 42, 2, frames + width);
    bool ok = !memcmp(frames, frames + width, sizeof(float) * width);
    m->ple4_prev[1] = 21;
    model_ple4_stage(m, 42, 2, frames + width);
    // The token half is independent of history. Engram must see the
    // change with EOS removed and ignore it with EOS in the window.
    ok = ok && !memcmp(frames, frames + width, sizeof(float) * m->n_embd) &&
         memcmp(frames + m->n_embd, frames + width + m->n_embd, sizeof(float) * ed);
    free(frames);
    return ok;
}

static bool run(model_t *a, model_t *b) {
    size_t bytes = model_recurrent_blob_bytes(a);
    uint8_t *before = malloc(bytes), *after = malloc(bytes);
    int32_t tokens[1024];
    bool ok = false;
    if (!before || !after || !eos_anchor(a)) goto done;
    for (int i = 0; i < 1024; i++)
        tokens[i] = i % 11 == 3 ? a->ple4_eos : (int32_t)(3 + (17 + i * 31) % (a->n_vocab - 3));
    int pos = 640;
    if (pos <= a->qsa_kraw_cap) goto done;
    for (int start = 0; start < pos; start += a->n_batch)
        if (!same_logits(a, model_forward_batch(a, tokens + start, a->n_batch, start, true),
                            model_forward_batch(b, tokens + start, b->n_batch, start, true))) goto done;
    for (int i = 0; i < 20; i++, pos++)
        if (!same_logits(a, model_forward(a, tokens[pos], pos), model_forward(b, tokens[pos], pos))) goto done;
    if (!same_fold(a, b, before, after, bytes)) goto done;
    const float *row = a->ple4_conv_hist + (size_t)8 * 4 * a->n_embd;
    for (int i = 1; i < 4; i++)
        if (!memcmp(row, row + (size_t)i * a->n_embd, sizeof(float) * a->n_embd)) goto done;
    printf("ple4 test: EOS anchor and four distinct streams beyond the raw index wrap\n");

    int mark = pos;
    if (!model_recurrent_mark(a, mark) || !model_forward(a, tokens[pos], pos) ||
        !model_recurrent_restore_mark(a)) goto done;
    model_kv_host_wrote(a, pos);
    int32_t replacement = (tokens[pos] + 1) % a->n_vocab;
    tokens[pos] = replacement;
    if (!same_logits(a, model_forward(a, replacement, pos), model_forward(b, replacement, pos))) goto done;
    pos++;
    if (!same_fold(a, b, before, after, bytes) ||
        !model_forward(a, tokens[pos], pos) ||
        !model_recurrent_blob_load(a, before, tokens, pos)) goto done;
    model_kv_host_wrote(a, pos);
    replacement = (tokens[pos] + 1) % a->n_vocab;
    tokens[pos] = replacement;
    if (!same_logits(a, model_forward(a, replacement, pos), model_forward(b, replacement, pos))) goto done;
    pos++;
    printf("ple4 test: turn mark and prefix fold preserve a different-token overwrite\n");

    for (int keep = 1; keep <= 2; keep++) {
        if (!model_recurrent_snapshot(a, pos) || !model_forward_verify(a, tokens + pos, 3, pos))
            goto done;
        if (!model_recurrent_restore_row(a, keep - 1)) {
            if (!model_recurrent_restore(a, pos)) goto done;
            model_forward_refold(a, tokens + pos, keep, pos);
        }
        model_forward_refold(b, tokens + pos, keep, pos);
        pos += keep;
        model_kv_host_wrote(a, pos);
        tokens[pos] = (tokens[pos] + 1) % a->n_vocab;
        if (!same_logits(a, model_forward(a, tokens[pos], pos), model_forward(b, tokens[pos], pos)) ||
            !same_fold(a, b, before, after, bytes)) goto done;
        pos++;
    }
    printf("ple4 test: zero and partial proposal acceptance preserve logits and fold\n");
    ok = true;
done:
    free(before);
    free(after);
    return ok;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc != 3 || (strcmp(argv[2], "cpu") && strcmp(argv[2], "cuda"))) return 2;
    bool cuda = !strcmp(argv[2], "cuda");
    model_params p = {0};
    p.n_ctx = 1024;
    p.n_batch = 64;
    p.n_threads = 2;
    p.kv_fp4 = true;
    p.gpu_mode = cuda ? GPU_AUTO : GPU_OFF;
    f16_init();
    model_t a, b;
    if (!model_load(&a, argv[1], &p)) return 1;
    if (!model_load(&b, argv[1], &p)) {
        model_free(&a);
        return 1;
    }
    bool ok = a.hc_count == 4 && a.ple4_layer == 1 && a.qsa &&
              (!cuda || (a.gpu && b.gpu && a.gpu_layers == a.n_layer &&
                         b.gpu_layers == b.n_layer && model_ple4_cuda_plan(&a).frame)) &&
              run(&a, &b) && (!cuda || (a.gpu && b.gpu));
    model_free(&b);
    model_free(&a);
    if (!ok) fprintf(stderr, "ple4 test: failed\n");
    return ok ? 0 : 1;
}
