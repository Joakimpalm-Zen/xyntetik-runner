// Gemma 3's attention scale is `query_pre_attn_scalar ** -0.5`
// (transformers' Gemma3Attention.scaling), and query_pre_attn_scalar is NOT
// always the head width: it is 256 = head_dim on the 270M/1B/4B/12B models
// and 168 = hidden_size / num_attention_heads on the 27B, whose heads are 128
// wide. The GGUF does not carry the scalar; llama.cpp recovers it from the
// size (62 blocks is the 27B, gemma_pytorch config.py). The runner used
// 1/sqrt(head_dim) for every size, so the 27B scored attention 1.146x too
// sharp at every layer.
//
// Anchor: the two expected scales are the published configs' rule applied
// to each fixture's geometry by hand -- n_embd 64 over 4 heads is 16, the
// head width is 8 -- not values read back from the loader.
#include "model.h"
#include "runner.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_fail = 0;
static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else        fprintf(stderr, "ok: %s\n", what);
}

static bool load(model_t *m, const char *path) {
    model_params p; memset(&p, 0, sizeof p);
    p.gpu_mode = GPU_OFF; p.n_threads = 1; p.n_ctx = 64; p.n_batch = 4;
    memset(m, 0, sizeof *m);
    if (!model_load(m, path, &p)) { fprintf(stderr, "cannot load %s\n", path); return false; }
    return true;
}

static void check_scale(const char *path, double want, const char *what) {
    model_t m;
    if (!load(&m, path)) { g_fail = 1; return; }
    char msg[160];
    for (int l = 0; l < m.n_layer; l++) {
        float got = model_attn_scale(&m, l);
        if (fabs((double)got - want) > 1e-6) {
            snprintf(msg, sizeof msg, "%s: layer %d scale %.6f, reference %.6f",
                     what, l, (double)got, want);
            ck(0, msg);
            model_free(&m);
            return;
        }
    }
    snprintf(msg, sizeof msg, "%s: every layer scales by %.6f", what, want);
    ck(1, msg);
    model_free(&m);
}

// R8.34: the attention scale 1 / sqrt(width), and MLA's mscale^2 / sqrt(qk), as a strict build computes them (the
// square root, then the divide, each rounded once), in every build. This file is compiled with each build's own
// flags, so the default, portable and T3 builds each check their own model.c. The expected bits were computed apart
// from the code under test: each operation in double, rounded once to float (exact for a square root and a divide of
// floats), and cross-checked by a strictly compiled C program. Under -ffast-math GCC on x86 had taken 1/sqrtf from
// an approximate reciprocal square root, one bit off at 24, 96, 112, 160 and 168; 64, 128 and 256 are exact.
static void check_bits(void) {
    static const struct { int w; uint32_t bits; } want[] = {
        { 24, 0x3e5105ebu }, { 64, 0x3e000000u }, { 96, 0x3dd105ebu }, { 112, 0x3dc18490u },
        { 128, 0x3db504f3u }, { 160, 0x3da1e89bu }, { 168, 0x3d9e01b3u }, { 256, 0x3d800000u },
    };
    char msg[160];
    int bad = 0;
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++) {
        float s = model_scale_inv_sqrt(want[i].w);
        uint32_t u;
        memcpy(&u, &s, sizeof u);
        if (u != want[i].bits) {
            snprintf(msg, sizeof msg, "1/sqrt(%d): bits %08x, the strict computation's %08x",
                     want[i].w, (unsigned)u, (unsigned)want[i].bits);
            ck(0, msg);
            bad++;
        }
    }
    // MLA: DeepSeek-V2-Lite's YaRN mscale (bits 3fa16205) over qk 192
    const uint32_t ms_bits = 0x3fa16205u, mla_want = 0x3deaf30eu;
    float ms, s;
    memcpy(&ms, &ms_bits, sizeof ms);
    s = model_scale_mla(ms, 192);
    uint32_t u;
    memcpy(&u, &s, sizeof u);
    if (u != mla_want) {
        snprintf(msg, sizeof msg, "MLA scale at qk 192: bits %08x, the strict computation's %08x",
                 (unsigned)u, (unsigned)mla_want);
        ck(0, msg);
        bad++;
    }
    if (!bad) ck(1, "the attention scale's bits are the strict computation's at widths 24 to 256, and MLA's at qk 192");
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *g27 = argc > 1 ? argv[1] : "test-gemma3-62.gguf";
    const char *g1  = argc > 2 ? argv[2] : "test-gemma3-26.gguf";
    // 62 blocks: the 27B's rule, 1 / sqrt(n_embd / n_head) = 1 / sqrt(16)
    check_scale(g27, 0.25, "gemma3 27B shape");
    // 26 blocks: the 1B's rule, 1 / sqrt(head_dim) = 1 / sqrt(8)
    check_scale(g1, 0.35355339059327373, "gemma3 1B shape");
    check_bits();
    if (!g_fail) puts("attention scale tests ok");
    return g_fail;
}
