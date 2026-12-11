/* Compare decode scheduling against a baseline build on the same token IDs.
 * The evidence combines raw float32 logits and live KV, index and fold bytes.
 * In timing mode there are no traces, snapshots or evidence writes in the loop.
 */
#include "compat.h"
#include "gpu.h"
#include "model.h"
#include "quants.h"
#include "test_stdout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool write_bytes(FILE *out, const void *data, size_t size) {
    return !size || fwrite(data, 1, size, out) == size;
}

static bool save_state(model_t *m, int pos, FILE *out, uint8_t *fold, size_t fold_size) {
    if (!model_kv_sync_host(m, pos) || !model_recurrent_blob_save(m, fold) ||
        !write_bytes(out, fold, fold_size))
        return false;
    for (int l = 0; l < m->n_layer; l++) {
        size_t kr = model_k_row_bytes(m, l), vr = model_v_row_bytes_own(m, l);
        if ((kr && !write_bytes(out, (uint8_t *)m->kcache + model_k_byte_off(m, l), kr * pos)) ||
            (vr && !write_bytes(out, (uint8_t *)m->vcache + model_v_byte_off(m, l), vr * pos)))
            return false;
    }
    size_t raw_rows = pos < m->qsa_kraw_cap ? pos : m->qsa_kraw_cap;
    size_t dim = (size_t)m->qwen4_index_dim;
    for (int l = 0; l < m->qsa_n_slots; l++) {
        const float *raw = m->qsa_kraw + (size_t)l * m->qsa_kraw_cap * dim;
        const float *grp = m->qsa_kgrp + (size_t)l * m->qsa_groups * dim;
        if (!write_bytes(out, raw, sizeof(float) * raw_rows * dim) ||
            !write_bytes(out, grp, sizeof(float) * (size_t)(pos / m->qsa_ratio) * dim))
            return false;
    }
    return write_bytes(out, m->ple4_prev, (size_t)pos * sizeof(int32_t));
}

static int32_t argmax(const float *logits, int n) {
    int32_t winner = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[winner]) winner = i;
    return winner;
}

static bool save_logits(FILE *out, const float *logits, int n) {
    if (!logits) return false;
    int32_t winner = argmax(logits, n);
    return write_bytes(out, &winner, sizeof winner) &&
           write_bytes(out, logits, (size_t)n * sizeof(float));
}

static bool exercise(model_t *m, const int32_t *ids, int warm, int steps, FILE *out) {
    const float *last = NULL;
    for (int start = 0; start < warm;) {
        int n = warm - start < m->n_batch ? warm - start : m->n_batch;
        last = model_forward_batch(m, ids + start, n, start, out && start + n == warm);
        if (m->kv_sync_failed || m->cpu_mv_failed) return false;
        start += n;
    }
    if (out && !save_logits(out, last, m->n_vocab)) return false;
    unsigned long splitk = gpu_splitk_dispatches();
    int pos = warm;
    double start = plat_now();
    for (; pos < warm + steps; pos++) {
        int tok = out ? argmax(last, m->n_vocab) : ids[pos];
        last = model_forward(m, tok, pos);
        if (!last || (out && !save_logits(out, last, m->n_vocab))) return false;
    }
    double ms = (plat_now() - start) * 1000.0 / steps;
    printf("qwen4-speed decode_ms=%.6f steps=%d splitk=%lu\n",
           ms, steps, gpu_splitk_dispatches() - splitk);
    if (!out) return true;

    size_t fold_size = model_recurrent_blob_bytes(m);
    uint8_t *fold = malloc(fold_size);
    bool ok = fold && save_state(m, pos, out, fold, fold_size);
    // Keep only the seed in the first round and one proposal in the second.
    // Score the next row after each rewind, then export its live state.
    for (int keep = 1; ok && keep <= 2; keep++) {
        ok = model_recurrent_snapshot(m, pos) && model_forward_verify(m, ids + pos, 3, pos);
        for (int r = 0; ok && r < 3; r++)
            ok = save_logits(out, model_spec_row_logits(m, r), m->n_vocab);
        if (ok && !model_recurrent_restore_row(m, keep - 1)) {
            ok = model_recurrent_restore(m, pos);
            if (ok) model_forward_refold(m, ids + pos, keep, pos);
        }
        pos += keep;
        if (ok) ok = save_logits(out, model_forward(m, ids[pos], pos), m->n_vocab);
        pos++;
        if (ok) ok = save_state(m, pos, out, fold, fold_size);
    }
    free(fold);
    if (ok) printf("qwen4-speed parity executed zero and partial proposal acceptance\n");
    return ok;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    if (argc != 8 || (strcmp(argv[2], "cpu") && strcmp(argv[2], "cuda"))) {
        fprintf(stderr, "usage: %s GGUF cpu|cuda CTX WARM STEPS IDS_OR_- PARITY_FILE_OR_-\n", argv[0]);
        return 2;
    }
    int ctx = atoi(argv[3]), warm = atoi(argv[4]), steps = atoi(argv[5]);
    if (ctx < 1 || warm < 1 || steps < 1 || warm > ctx - 8 || steps > ctx - warm - 8) return 2;
    bool cuda = !strcmp(argv[2], "cuda");
    model_params p = {0};
    p.n_ctx = ctx;
    p.n_batch = 64;
    p.n_threads = 8;
    p.gpu_mode = cuda ? GPU_AUTO : GPU_OFF;
    f16_init();
    model_t m;
    if (!model_load(&m, argv[1], &p)) return 1;
    bool ok = false;
    FILE *out = NULL;
    int32_t *ids = NULL;
    if (!m.qsa || !m.qsa_kraw || !m.qsa_kgrp || !m.ple4_prev || !model_has_recurrent(&m) ||
        (cuda && (!m.gpu || m.cpu_moe || m.gpu_layers != m.n_layer))) {
        fprintf(stderr, "qwen4-speed: required QSA and full model route did not load\n");
        goto done;
    }
    int count = warm + steps + 8;
    ids = malloc((size_t)count * sizeof(*ids));
    if (!ids) goto done;
    if (strcmp(argv[6], "-")) {
        FILE *input = fopen(argv[6], "rb");
        if (!input) goto done;
        size_t read = fread(ids, sizeof(*ids), (size_t)count, input);
        fclose(input);
        if (read != (size_t)count) goto done;
    } else {
        uint32_t rng = 19;
        for (int i = 0; i < count; i++) {
            rng = rng * 1664525u + 1013904223u;
            ids[i] = (int32_t)((rng >> 8) % (uint32_t)m.n_vocab);
        }
    }
    for (int i = 0; i < count; i++)
        if (ids[i] < 0 || ids[i] >= m.n_vocab) goto done;
    if (strcmp(argv[7], "-") && !(out = fopen(argv[7], "wb"))) goto done;
    ok = exercise(&m, ids, warm, steps, out);
    const char *route = m.gpu ? gpu_route_detail(&m) : "cpu";
    printf("qwen4-speed route %s\n", route);
    if (cuda && (!m.gpu || m.gpu_layers != m.n_layer)) ok = false;
done:
    if (out && fclose(out) != 0) ok = false;
    free(ids);
    model_free(&m);
    if (!ok) fprintf(stderr, "qwen4-speed: failed\n");
    return ok ? 0 : 1;
}
