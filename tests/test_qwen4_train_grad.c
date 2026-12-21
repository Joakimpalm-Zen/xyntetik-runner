#include "model.h"
#include "gpu.h"
#include "quants.h"
#include "test_stdout.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { E = 32, HC = 4, HCD = HC * E, T = 13, MIX_T = 38 };

static float sample(int i, int seed) {
    return (float)((i * (29 + 2 * seed) + 71 * seed) % 151 - 75) / 91.0f;
}

static double dot(const float *a, const float *b, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double)a[i] * b[i];
    return sum;
}

static bool near(const char *site, double got, double want, double abs_tol) {
    if (fabs(got - want) <= abs_tol + 0.005 * fabs(want)) return true;
    fprintf(stderr, "%s: adjoint %.10g, centered difference %.10g\n", site, got, want);
    return false;
}

static bool combine_anchor(model_t *m) {
    float inject[HC] = {0}, branch[E] = {2}, dy[HCD] = {0};
    float dx[HCD], db[E], di[HC];
    for (int c = 0; c < HC; c++) dy[c * E] = (float)(c + 1);
    model_hc_combine_bw(m, inject, branch, dy, dx, db, di);
    for (int c = 0; c < HC; c++)
        if (di[c] != (float)(c + 1) / 4) return false;
    // At inject = 0 the residual weight is 1, its slope is 1 / 8.
    return !memcmp(dx, dy, sizeof dx) && db[0] == 10.0f && db[1] == 0.0f;
}

static double hc_loss(model_t *m, const model_hc_weights *w, const float *x,
                      const float *dy) {
    float mixed[E], branch[E];
    memcpy(m->x_hc, x, sizeof(float) * HCD);
    model_hc_mix(m, w, mixed, E, 1);
    if (!w->inject) return dot(mixed, dy, E);
    for (int j = 0; j < E; j++)
        branch[j] = 0.25f * mixed[j] + 0.125f * mixed[(j + 1) % E] + sample(j, 6);
    model_hc_combine(m, branch, E, 1);
    return dot(m->x_hc, dy, HCD);
}

static bool hc_gradient(model_t *m, const model_hc_weights *base, const char *label) {
    // Amplify the toy's gates so an omitted low-rank or injection adjoint
    // moves the finite differences beyond the fp32 subtraction noise.
    gguf_tensor down = *base->down, up_w = *base->up, inject;
    down.scale *= 8.0f;
    up_w.scale *= 8.0f;
    if (base->inject) { inject = *base->inject; inject.scale *= 4.0f; }
    const model_hc_weights weights = {base->norm, &down, &up_w, base->inject ? &inject : NULL};
    const model_hc_weights *w = &weights;
    float x[HCD], up[HCD], dx[HCD] = {0}, mixed[E], branch[E], dmix[E], db[E], di[HC];
    for (int i = 0; i < HCD; i++) {
        x[i] = sample(i, 2);
        up[i] = sample(i, 5);
    }
    memcpy(m->x_hc, x, sizeof x);
    model_hc_mix(m, w, mixed, E, 1);
    if (w->inject) {
        for (int j = 0; j < E; j++)
            branch[j] = 0.25f * mixed[j] + 0.125f * mixed[(j + 1) % E] + sample(j, 6);
        model_hc_combine_bw(m, m->hc_inject, branch, up, dx, db, di);
        for (int j = 0; j < E; j++) dmix[j] = 0.25f * db[j] + 0.125f * db[(j + E - 1) % E];
    } else memcpy(dmix, up, sizeof dmix);
    if (!model_hc_mix_bw(m, w, x, dmix, w->inject ? di : NULL, dx)) return false;
    for (int i = 0; i < HCD; i++) {
        float s = x[i], hi = s + 0.006f, lo = s - 0.006f;
        x[i] = hi;
        double plus = hc_loss(m, w, x, up);
        x[i] = lo;
        double minus = hc_loss(m, w, x, up);
        x[i] = s;
        if (!near(label, dx[i], (plus - minus) / (hi - lo), 9e-5)) return false;
    }
    return true;
}

static bool ple_forward(model_t *m, const int32_t *tokens, const float *x,
                        float *out, int rows) {
    model_recurrent_reset(m);
    for (int pos = 0; pos < T; pos += rows) {
        int n = T - pos < rows ? T - pos : rows;
        size_t bytes = sizeof(float) * (size_t)n * HCD;
        memcpy(m->x_hc, x + (size_t)pos * HCD, bytes);
        if (!model_ple4_block_host(m, m->ple4_layer, tokens + pos, n, pos, NULL)) return false;
        memcpy(out + (size_t)pos * HCD, m->x_hc, bytes);
    }
    return true;
}

static bool ple_gradient(model_t *m, const int32_t *tokens) {
    float x[T * HCD], dy[T * HCD], dx[T * HCD], out[T * HCD], solo[T * HCD];
    for (int i = 0; i < T * HCD; i++) {
        x[i] = sample(i, 1);
        // The last row's convolution must contribute to earlier positions.
        dy[i] = i / HCD == T - 1 ? sample(i, 7) : 0.0f;
    }
    layer_t *ly = &m->layers[m->ple4_layer];
    for (int i = 0; i < HCD * m->ple4_conv_kernel; i++) ly->ple4_conv_w[i] *= 12.0f;
    if (!model_lora_tape_begin(m, T)) return false;
    float *entry = m->tape + (size_t)m->ple4_layer * T * HCD;
    memcpy(entry, x, sizeof x);
    memcpy(dx, dy, sizeof dy);
    bool ok = ple_forward(m, tokens, x, out, 4) && model_ple4_bw(m, dx);
    if (ok) {
        float solo_dx[T * HCD];
        memcpy(solo_dx, dy, sizeof dy);
        ok = ple_forward(m, tokens, x, solo, 1) && model_ple4_bw(m, solo_dx) &&
             !memcmp(out, solo, sizeof out) && !memcmp(dx, solo_dx, sizeof dx);
    }
    model_lora_tape_end(m);
    if (!ok) return false;
    // The t=12 loss reaches t=3 (offset 9) across three forward rounds.
    for (int first = 0; first < T; first++) {
        float direction[HCD];
        for (int i = 0; i < HCD; i++) direction[i] = sample(i + first, 9);
        const float h = 0.001f;
        float *row = x + first * HCD;
        float saved[HCD];
        memcpy(saved, row, sizeof saved);
        for (int i = 0; i < HCD; i++) row[i] = saved[i] + h * direction[i];
        if (!ple_forward(m, tokens, x, out, 4)) return false;
        double plus = dot(out, dy, T * HCD);
        for (int i = 0; i < HCD; i++) row[i] = saved[i] - h * direction[i];
        if (!ple_forward(m, tokens, x, out, 4)) return false;
        double minus = dot(out, dy, T * HCD);
        memcpy(row, saved, sizeof saved);
        double analytic = dot(dx + first * HCD, direction, HCD);
        if (!near("PLE4", analytic, (plus - minus) / (2 * h), 3e-4)) return false;
    }
    double early = dot(dx + 3 * HCD, dx + 3 * HCD, HCD);
    if (!(early > 1e-6) || dot(dx + 4 * HCD, dx + 4 * HCD, HCD) != 0) return false;

    // Keep every dot strictly inside the signed floor, then test exact
    // zero too. Each forward gate is locally constant there, so the
    // residual path must be the entire adjoint under the zero convention.
    if (!model_lora_tape_begin(m, T)) return false;
    entry = m->tape + (size_t)m->ple4_layer * T * HCD;
    memcpy(entry, x, sizeof x);
    for (int repeat = 0; ok && repeat < 2; repeat++) {
        for (int i = 0; i < HCD; i++) ly->ple4_norm_key[i] = repeat ? 0.0f : 1e-9f;
        memcpy(dx, dy, sizeof dy);
        ok = ple_forward(m, tokens, x, out, 4) && model_ple4_bw(m, dx) && !memcmp(dx, dy, sizeof dx);
    }
    model_lora_tape_end(m);
    return ok;
}

static bool wide_tape(model_t *m, const int32_t *tokens) {
    if (!model_lora_tape_begin(m, T)) return false;
    bool ok = model_lora_tape_width(m) == HCD;
    for (int t = 0; ok && t < T; t += 4) {
        const int n = T - t < 4 ? T - t : 4;
        ok = model_forward_batch(m, tokens + t, n, t, true) != NULL;
        for (int b = 0; ok && b < n; b++) {
            const float *entry = m->tape + (size_t)(t + b) * HCD;
            const float *last = m->tape + ((size_t)m->n_layer * T + t + b) * HCD;
            for (int c = 1; c < HC; c++) ok = ok && !memcmp(entry, entry + c * E, sizeof(float) * E);
            ok = ok && !memcmp(last, model_hidden_row(m, b), sizeof(float) * HCD) &&
                 memcmp(last, last + E, sizeof(float) * E);
        }
    }
    model_lora_tape_end(m);
    return ok;
}

static bool mixer_nll(model_t *m, const int32_t *tokens, double *out) {
    double loss = 0;
    model_rope_for_len(m, MIX_T);
    for (int t = 0; t < MIX_T - 1; t++) {
        const float *logits = model_forward(m, tokens[t], t);
        if (!logits) return false;
        double max = logits[0];
        for (int i = 1; i < m->n_vocab; i++) if (logits[i] > max) max = logits[i];
        double sum = 0;
        for (int i = 0; i < m->n_vocab; i++) sum += exp((double)logits[i] - max);
        loss += max + log(sum) - (double)logits[tokens[t + 1]];
    }
    *out = loss;
    return true;
}

static bool mixer_direction(model_t *m, const int32_t *tokens, int l, int slot, int side, int part) {
    int n = 0, gn = 0;
    float *p = model_lora_param(m, l, slot, side, &n);
    const float *g = model_lora_gradbuf(m, l, slot, side, &gn);
    if (!p || !g || n < 1 || n != gn) return false;
    const float *a, *b;
    float scale;
    int rank = 0, ni, no;
    if (part >= 0 && !model_lora_slot(m, l, slot, &a, &b, &rank, &scale, &ni, &no)) return false;
    int rows = part >= 0 ? rank * model_head_dim(m, l) : n;
    double norm = 0.0;
    for (int i = 0; i < n; i += rows)
        if (part < 0 || (i / rows) % 2 == part) norm += dot(g + i, g + i, rows);
    norm = sqrt(norm);
    if (!(norm > 1e-5)) {
        fprintf(stderr, "mixer %d/%d/%d has no resolved gradient\n", l, slot, side);
        return false;
    }
    float *save = malloc(sizeof(float) * (size_t)n);
    if (!save) return false;
    memcpy(save, p, sizeof(float) * (size_t)n);
    const float h = (float)fmin(0.02, 0.002 / sqrt(norm));
    double plus = 0.0, minus = 0.0;
    for (int i = 0; i < n; i++)
        if (part < 0 || (i / rows) % 2 == part) p[i] = save[i] + h * (float)(g[i] / norm);
    bool ok = mixer_nll(m, tokens, &plus);
    for (int i = 0; i < n; i++)
        if (part < 0 || (i / rows) % 2 == part) p[i] = save[i] - h * (float)(g[i] / norm);
    ok = ok && mixer_nll(m, tokens, &minus);
    memcpy(p, save, sizeof(float) * (size_t)n);
    free(save);
    char name[64];
    snprintf(name, sizeof name, "mixer %d/%d/%d %s", l, slot, side,
             part < 0 ? "whole projection" : part == 0 ? "Q rows" : "gate rows");
    return ok && near(name, norm, (plus - minus) / (2 * h), 1.8e-4);
}

static bool mixer_backward(model_t *m, const int32_t *tokens, double *loss) {
    bool ok = model_lora_backward(m, tokens, MIX_T, loss);
#ifdef RUNNER_GPU_METAL
    if (m->train_dev) {
        double f, t, kf, kt;
        long nf, nt;
        gpu_train_prof(m, &f, &nf, &t, &nt, &kf, &kt);
        printf("Metal training products: %ld forward and %ld transposed\n", nf, nt);
        int on_device, on_cpu;
        size_t dev, host, budget;
        bool limited;
        gpu_train_placement(m, &on_device, &dev, &on_cpu, &host, &budget, &limited);
        ok = ok && nf > 0 && nt > 0 && on_device > 0 && on_cpu == 0;
        m->train_dev = false;
        gpu_train_free(m);
    }
#endif
    return ok;
}

static bool mixer_gradient(model_t *m, const int32_t *tokens, const char *adapter) {
    if (m->n_expert != 256 || m->n_expert_used != 8 || !model_lora_load(m, adapter, 1.0f)) return false;
    // Device runs keep the original scales so the expert products also run on Metal.
    bool device = false;
#ifdef RUNNER_GPU_METAL
    device = getenv("RUNNER_TEST_TRAIN_DEV") != NULL;
#endif
    // Strengthen both mixture derivatives on the small fixture. Keep each
    // tensor's original codes and exercise the real per-tensor scale path.
    for (int l = 0; !device && l < m->n_layer; l++) {
        layer_t *ly = &m->layers[l];
        ly->ffn_gate_inp->scale *= 4.0f;
        ly->ffn_gate_exps->scale *= 8.0f;
        ly->ffn_up_exps->scale *= 8.0f;
        ly->ffn_down_exps->scale *= 8.0f;
        ly->w_gate_shexp->scale *= 8.0f;
        ly->w_up_shexp->scale *= 8.0f;
        ly->w_down_shexp->scale *= 8.0f;
        ly->ffn_gate_inp_shexp->scale *= 8.0f;
    }
    double taped = 0.0, solo = 0.0;
#if defined(RUNNER_GPU_METAL) && defined(RUNNER_T3_BUILD)
    // Keep an exact tape vs forward-only check in canonical arithmetic on
    // the very same weights (including the unscaled experts) as the device.
    double cpu_tape = 0.0;
    if (device) {
        if (!mixer_backward(m, tokens, &cpu_tape)) return false;
        model_lora_grad_zero(m);  // only the Metal gradients go to the FD checks
    }
#endif
#ifdef RUNNER_GPU_METAL
    if (device) {
        if (!gpu_train_init(m)) return false;
        m->train_dev = true;
    }
#endif
    bool ok = mixer_backward(m, tokens, &taped);
    ok = ok && model_seq_nll(m, tokens, MIX_T, NULL, &solo);
    bool match = taped == solo;
#if defined(RUNNER_GPU_METAL) && defined(RUNNER_T3_BUILD)
    if (device) {
        // k_tmm_neon_f32 matches the native arm64 reduction. T3's
        // canon_dot_f32 uses an eight-lane tree. Require the two orders
        // to give the identical binary32 loss, and the two canonical
        // losses to agree in binary64. Keep every CPU finite difference.
        match = cpu_tape == solo && fp_isfinite((float)solo) && (float)taped == (float)solo;
        printf("Qwen4 T3 mixer: CPU tape %.17g, solo %.17g, Metal tape %.17g, |gap| %.17g\n",
               cpu_tape, solo, taped, fabs(taped - solo));
    }
#endif
    ok = ok && fp_isfinite(taped) && fp_isfinite(solo) && match;
    if (!ok) fprintf(stderr, "Qwen4 mixer tape loss %.17g, solo loss %.17g\n", taped, solo);
    int checks = 0;
    for (int l = 0; ok && l < m->n_layer; l++) {
        bool rec = m->layers[l].recurrent;
        for (int slot = rec ? LW_QKV : LW_Q; ok && slot <= (rec ? LW_SSMO : LW_O); slot++)
            for (int side = 0; ok && side < 2; side++) {
                ok = mixer_direction(m, tokens, l, slot, side, -1);
                checks++;
            }
        for (int part = 0; ok && !rec && part < 2; part++) {
            ok = mixer_direction(m, tokens, l, LW_Q, 1, part);
            checks++;
        }
    }
    if (ok) printf("ok: %d %s mixer directions through 256-expert top-8 and gated shared experts\n",
                   checks, m->qsa_kraw ? "sparse QSA" : "dense");
    model_lora_free(m);
    return ok && checks == 40;
}

#ifdef RUNNER_GPU_METAL
static bool metal_admission(const char *path, const char *adapter) {
    model_t m;
    model_params p = {.n_ctx = 40, .n_batch = 8, .n_threads = 2,
                      .kv_f32 = true, .gpu_mode = GPU_OFF};
    char why[128] = "";
    if (!model_load(&m, path, &p)) return false;
    bool cpu = !model_uses_gpu(&m) && model_lora_train_supported(&m, why, sizeof why);
    model_free(&m);
    p.gpu_mode = GPU_AUTO;
    if (!model_load(&m, path, &p)) return false;
    bool metal = !strcmp(model_backend_name(&m), "metal");
    bool refused = !model_lora_train_supported(&m, why, sizeof why) &&
                   strstr(why, "requires a CPU-only model load");
    // A switch to the bare model must release the borrowed adapter's
    // device storage even if there is never another adapted forward.
    lora_set *ls = model_lora_set_load(&m, adapter, 1.0f);
    bool active = ls && model_lora_use(&m, ls) && model_forward(&m, 1, 0) &&
                  gpu_ink2_lora_pairs_live() > 0;
    bool released = model_lora_use(&m, NULL) && gpu_ink2_lora_pairs_live() == 0;
    model_free(&m);
    model_lora_set_free(ls);
    if (!active || !released) {
        fprintf(stderr, "Qwen4 device pairs on adapter switch: active %d, released %d\n", active, released);
        return false;
    }
    if (!cpu || !metal || !refused)
        fprintf(stderr, "Qwen4 LoRA admission: CPU supported %d, Metal active %d, refusal %d (%s)\n",
                cpu, metal, refused, why);
    return cpu && metal && refused;
}
#endif

// The publisher comparison needs the file's original weights and live
// discrete choices on both backends. Write the same records as test-lora-grad.
static bool dump_grads(model_t *m, const int32_t *tokens, const char *adapter, const char *path) {
    if (!model_lora_load(m, adapter, 1.0f)) return false;
    if (getenv("RUNNER_TEST_TRAIN_DEV")) {
#ifdef RUNNER_GPU_METAL
        if (!gpu_train_init(m)) return false;
        m->train_dev = true;
#else
        return false;
#endif
    }
    int32_t sequence[MIX_T];
    for (int i = 0; i < MIX_T; i++) sequence[i] = tokens[i % T];
    double loss = 0;
    if (!mixer_backward(m, sequence, &loss)) return false;
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(&loss, sizeof loss, 1, f) == 1;
    for (int l = 0; l < m->n_layer; l++) {
        for (int slot = 0; slot < LW_SLOTS; slot++) {
            for (int side = 0; side < 2; side++) {
                int n = 0;
                const float *g = model_lora_gradbuf(m, l, slot, side, &n);
                if (!g || n <= 0) continue;
                int32_t header[] = { l, slot, side, n };
                ok = ok && fwrite(header, sizeof header, 1, f) == 1 &&
                     fwrite(g, sizeof *g, (size_t)n, f) == (size_t)n;
            }
        }
    }
    return fclose(f) == 0 && ok;
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    f16_init();
#ifdef RUNNER_GPU_METAL
    if (argc == 4 && !strcmp(argv[2], "metal-admission"))
        return metal_admission(argv[1], argv[3]) ? 0 : 1;
#endif
    bool dump = argc == 5 && !strcmp(argv[3], "dump");
    if (!dump && (argc < 2 || argc > 4 || (argc == 4 && strcmp(argv[3], "sparse")))) return 2;
    model_params p = {.n_ctx = argc >= 3 ? 40 : 64, .n_batch = 8, .n_threads = 2,
                      .kv_f32 = argc >= 3, .gpu_mode = GPU_OFF};
    model_t m;
    if (!model_load(&m, argv[1], &p)) return 1;
    const int32_t tokens[T] = {3, 73, 81, 33, 2, 55, 17, 81, 9, 3, 65, 16, 97};
    if (dump) {
        bool written = dump_grads(&m, tokens, argv[2], argv[4]);
        model_free(&m);
        return written ? 0 : 1;
    }
    const layer_t *layer = &m.layers[1];
    model_hc_weights attn = {layer->hc_attn_norm, layer->hc_attn_down, layer->hc_attn_up, layer->hc_attn_inject};
    model_hc_weights ffn = {layer->hc_ffn_norm, layer->hc_ffn_down, layer->hc_ffn_up, layer->hc_ffn_inject};
    model_hc_weights head = {m.hc_head_norm, m.hc_head_down, m.hc_head_up, NULL};
    char why[128] = "";
    bool ok = m.n_embd == E && m.hc_count == HC && m.ple4_layer == 1 &&
              model_lora_train_supported(&m, why, sizeof why);
    ok = ok && combine_anchor(&m) && hc_gradient(&m, &attn, "HC attention") &&
         hc_gradient(&m, &ffn, "HC FFN") && hc_gradient(&m, &head, "HC head");
    if (ok) puts("ok: HC combine anchor and 384 HC finite differences");
    ok = ok && wide_tape(&m, tokens);
    if (ok) puts("ok: four streams at layer entry and before the output mixer");
    if (ok && argc >= 3) {
        int32_t mix_tokens[MIX_T];
        for (int t = 0; t < MIX_T; t++) mix_tokens[t] = tokens[t % T];
        // The sparse fixture has two budget groups. Its replay drops
        // complete groups while the incomplete tail still attends.
        ok = (m.qsa_kraw != NULL) == (argc == 4);
        if (argc == 4)
            ok = ok && m.qsa_ratio == 4 && m.qsa_budget == 8 && m.qsa_slot[3] == 0;
        if (ok) ok = mixer_gradient(&m, mix_tokens, argv[2]);
    }
    ok = ok && ple_gradient(&m, tokens);
    if (ok) puts("ok: 13 PLE4 directions, dilated history, round identity and clamped gate");
    model_free(&m);
    if (!ok) fprintf(stderr, "Qwen4 gradient check failed\n");
    return ok ? 0 : 1;
}
