// Adaptation D3 gate: the backward pass against finite differences.
//
// The RED-first equivalent for gradients: for every adapted projection slot
// (attention q/k/v/output + ffn gate/up/down, both layers of the fixture,
// A and B sides), perturb sampled coordinates and compare the analytic
// gradient against the central difference of the ACTUAL loss the engine
// computes. A backward pass that used the wrong input, the wrong side of a
// residual, a wrong softmax jacobian or a wrong rope adjoint lands orders of
// magnitude outside the float-forward FD noise this tolerates.
//
// Also pins gradient DETERMINISM — two identical backward calls produce
// byte-identical gradient buffers and bit-equal losses — the property the
// whole "same data + same seed -> byte-identical adapter" claim (D5) stands
// on.
//
//     ./test-lora-grad test.gguf test-lora.full.gguf
#include "runner.h"
#include "gate_gpu.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); \
    fprintf(stderr, "\n"); g_fail = 1; } } while (0)

enum { T = 14 };

// R8.27: the backward's xIELU piece counts as the gate prints them. One
// counter takes every pre-activation of a backward, layers times n_ff times
// tokens: 64 layers at n_ff 16384 and 2048 tokens is 2^31, past INT_MAX, so
// the counters are 64-bit and the line prints them whole.
_Static_assert(_Generic(((model_t *)0)->train_xielu_pieces[0], int64_t: 1, default: 0),
               "train_xielu_pieces must be int64_t: one backward can pass INT_MAX");
static void xielu_pieces_line(char *buf, size_t n, const int64_t pc[3]) {
    snprintf(buf, n, "%lld below eps, %lld in eps..0, %lld above 0",
             (long long)pc[0], (long long)pc[1], (long long)pc[2]);
}

static double run_backward(model_t *m, const int32_t *toks) {
    double loss = 0;
    model_lora_grad_zero(m);
    if (!model_lora_backward(m, toks, T, &loss)) {
        CHECK(0, "model_lora_backward failed");
        return 0;
    }
    CHECK(fp_isfinite(loss), "nonfinite backward loss");
    return loss;
}

// R8.24.1 B R4: the AdamW moments as a checkpoint's .optim holds them
// (model_lora_optim_write through a file at path), read back whole; NULL on a
// failure. r4_moments_set: the moments from such a file (model_lora_optim_read).
static unsigned char *r4_moments(model_t *m, const char *path, size_t *n) {
    FILE *f = fopen(path, "wb");
    if (!f) return NULL;
    bool ok = model_lora_optim_write(m, f);
    ok = fclose(f) == 0 && ok;
    f = ok ? fopen(path, "rb") : NULL;
    if (!f) return NULL;
    unsigned char *b = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        long len = ftell(f);
        b = len > 0 ? malloc((size_t)len) : NULL;
        if (b && (fseek(f, 0, SEEK_SET) != 0 || fread(b, 1, (size_t)len, f) != (size_t)len)) {
            free(b);
            b = NULL;
        }
        *n = b ? (size_t)len : 0;
    }
    fclose(f);
    return b;
}
static bool r4_moments_set(model_t *m, const char *path) {
    FILE *f = fopen(path, "rb");
    char why[160];
    bool ok = f && model_lora_optim_read(m, f, why, sizeof why);
    if (f) fclose(f);
    return ok;
}

#include "test_stdout.h"
int main(int argc, char **argv) {
    test_stdout_by_line();
    const char *base = argc > 1 ? argv[1] : "test.gguf";
    const char *adapter = argc > 2 ? argv[2] : "test-lora.full.gguf";
    // "stiff" (R8.9.6): a fixture whose loss the f16 KV staircase makes
    // unresolvable per coordinate (per-layer embeddings, shared KV, the
    // weightless V norm: the set of coordinates that miss changes with the
    // FD step, which a jacobian bias never does). Per-coordinate misses are
    // reported, not failed; the whole-adapter directional derivative and
    // the gradient cosine are the checks. Established on the muse fixture
    // in R8.9.4 as a reading, made a mode here.
    // The mode is one word, or several joined by commas ("slots,kvf32").
    const char *mode = argc > 3 ? argv[3] : "";
#define MODE_HAS(w) (strstr(mode, w) != NULL)
    bool stiff = MODE_HAS("stiff");
    // "strict" (R17.3): the sparse-MoE fixtures. An attention adapter's
    // gradient reaches its layer input through the frozen experts AND the
    // router's softmax weights, and the router's share is small next to the
    // 5% per-coordinate tolerance: a mutation that dropped the router term
    // passed every check at 5% (worst rel err 0.013 to 0.020 on the three
    // MoE fixtures) while the correct backward reads 0. Strict holds the
    // resolved coordinates to 0.5%.
    bool strict = MODE_HAS("strict");
    // "slots" (R8.16): also a directional derivative along each projection
    // slot's own coordinates. The whole-adapter direction is dominated by
    // the large slots: on the qwen35 fixture a backward that dropped the
    // DeltaNet decay's gradient (the ssm_alpha slot, gradients near 1e-3)
    // passed it at cosine 0.99983, where its own direction reads an
    // analytic 0 against a nonzero finite difference.
    bool slots = MODE_HAS("slots");
    // "kvf32" (R4.50.3): the KV rows in f32 (--train-kv-f32's cache), not f16. olmo2 normalises every branch output
    // (post-norm-only blocks), which amplifies the f16 rows' rounding into the loss: on its fixtures 62 and 48 of 168
    // coordinates went unresolved by the finite difference (the f16 staircase), against 0 with f32 rows and a
    // cosine of 1.000000, the per-slot directions then within 2e-5. That rounding also blurs the k slot's slope by
    // about 1%, so the live control below runs in this mode only.
    bool kvf32 = MODE_HAS("kvf32");
#undef MODE_HAS
    f16_init();
    model_params p;
    memset(&p, 0, sizeof(p));
    p.gpu_mode = GPU_OFF;
    p.n_threads = 2;
    p.n_ctx = 64;
    p.n_batch = 32;
    p.kv_f32 = kvf32;
    // the adapter is loaded after the model: a model whose cheapest form cannot carry one (deepseek2's absorbed
    // MLA) loads the form that can, as runner's own adapter loads do
    p.lora_requests = true;
    model_t m;
    memset(&m, 0, sizeof(m));
    if (!model_load(&m, base, &p)) {
        fprintf(stderr, "FAIL: cannot load %s\n", base);
        return 1;
    }
    if (!model_lora_load(&m, adapter, 1.0f)) {
        fprintf(stderr, "FAIL: cannot load adapter %s\n", adapter);
        return 1;
    }
    // R18.11: a model that only serves an adapter carries no training state. The adapter is loaded as
    // --lora loads it and forwards run as a request does; nothing a training step allocates may exist
    // yet. The per-request path (the server's adapter registry installs a set with model_lora_use) is
    // checked on a second instance. The positive control follows the first backward below.
    CHECK(!model_has_training_state(&m), "loading an adapter allocated training state");
    for (int t = 0; t < 6; t++) model_forward(&m, 3 + t, t);
    CHECK(!model_has_training_state(&m), "serving an adapter allocated training state");
    {
        model_t s;
        memset(&s, 0, sizeof(s));
        char why[256];
        if (model_load(&s, base, &p) && !model_lora_serve_supported(&s, why, sizeof why)) {
            printf("lora-grad: no per-request adapters on this family (%s)\n", why);
            model_free(&s);
        } else if (s.n_layer > 0) {
            lora_set *ls = model_lora_set_load(&s, adapter, 1.0f);
            CHECK(ls && model_lora_use(&s, ls), "cannot install the adapter per request");
            for (int t = 0; t < 6; t++) model_forward(&s, 3 + t, t);
            CHECK(!model_has_training_state(&s), "a per-request adapter allocated training state");
            model_lora_use(&s, NULL);
            model_lora_set_free(ls);
            model_free(&s);
        } else {
            CHECK(0, "cannot load %s a second time", base);
        }
    }
    printf("ok: serving an adapter, loaded or per request, allocates no training state\n");

    // RUNNER_TEST_TRAIN_DEV=1 (R8.19): every check below in --train-gpu's
    // device mode. Its products are not the CPU's bits, so the central
    // differences of its own loss hold its gradient only if the taped
    // forward and the recompute see the same values (the batch-invariant
    // product); a CUDA host runs it, anywhere else it skips.
    if (getenv("RUNNER_TEST_TRAIN_DEV")) {
        if (!gpu_train_init(&m)) {
            if (gate_no_device("lora-grad")) return 1;
            printf("lora-grad: device mode needs a CUDA device, skipping (not passing)\n");
            return 0;
        }
        m.train_dev = true;
        printf("lora-grad: device mode (every weight product on the GPU)\n");
    }
    int32_t toks[T];
    for (int i = 0; i < T; i++) toks[i] = 3 + (i * 7) % (m.n_vocab - 4);

    // ---- the activation derivative itself, against central differences of
    // the forward's own gated_act (u = 1), both kinds, over the range real
    // pre-activations occupy. Decisive where the fixture-level gate is not:
    // a SiLU derivative substituted for GELU's passes the whole-adapter
    // check at fixture scale but fails here at |g| ~ 1 by more than 5%.
    {
        const int kinds[2] = { ACT_SILU, ACT_GELU };
        double worst_act = 0;
        for (int k = 0; k < 2; k++)
            for (double g = -6.0; g <= 6.0; g += 0.05) {
                const double h = 1e-2;
                double fd = ((double)model_ffn_act(kinds[k], (float)(g + h), 1.0f) -
                             (double)model_ffn_act(kinds[k], (float)(g - h), 1.0f)) / (2 * h);
                double an = model_ffn_act_deriv(kinds[k], (float)g);
                double err = fabs(fd - an);
                if (err > worst_act) worst_act = err;
                CHECK(err < 2e-3, "act_d(%s, %.2f) = %.6f, central difference %.6f",
                      kinds[k] == ACT_GELU ? "gelu" : "silu", g, an, fd);
            }
        printf("ok: activation derivatives match central differences, worst abs err %.2e\n",
               worst_act);
    }

    // ---- gpt-oss's clamped GLU (ACT_SWIGLU_OAI), its adjoint (model_ffn_oai_bw, the backward's own) against
    // central differences of the forward's gated_act in each variable, on a grid that keeps every difference off
    // the clamps (g < 7 - h, |u| < 7 - h), then at the clamps themselves, where torch.clamp, the publisher's,
    // passes the gradient inclusively: at g = 7 and u = +-7 exactly the gradient passes, one ulp beyond it is 0
    {
        double worst_oai = 0;
        const double h = 1e-2;
        for (double g = -9.0; g <= 6.9; g += 0.13)
            for (double u = -6.9; u <= 6.9; u += 0.37) {
                float dg = 0, du = 0;
                model_ffn_oai_bw((float)g, (float)u, 1.0f, &dg, &du);
                double fg = ((double)model_ffn_act(ACT_SWIGLU_OAI, (float)(g + h), (float)u) -
                             (double)model_ffn_act(ACT_SWIGLU_OAI, (float)(g - h), (float)u)) / (2 * h);
                double fu = ((double)model_ffn_act(ACT_SWIGLU_OAI, (float)g, (float)(u + h)) -
                             (double)model_ffn_act(ACT_SWIGLU_OAI, (float)g, (float)(u - h))) / (2 * h);
                double err = fmax(fabs(fg - dg), fabs(fu - du)) / (1.0 + fmax(fabs(fg), fabs(fu)));
                if (err > worst_oai) worst_oai = err;
                CHECK(err < 2e-3, "oai glu at (%.2f, %.2f): d g %.6f vs %.6f, d u %.6f vs %.6f", g, u, dg, fg, du, fu);
            }
        const float L = 7.0f, above = nextafterf(L, 100.0f), below_neg = nextafterf(-L, -100.0f);
        float dg = 0, du = 0, dg2 = 0, du2 = 0;
        model_ffn_oai_bw(L, 1.0f, 1.0f, &dg, &du);              // g = 7 exactly: passes
        model_ffn_oai_bw(above, 1.0f, 1.0f, &dg2, &du2);        // one ulp above: clamped
        CHECK(dg > 0.0f && dg2 == 0.0f, "oai glu gate clamp at 7: d g %g at 7, %g one ulp above", dg, dg2);
        CHECK(du == du2 && du > 0.0f, "oai glu: d u at g 7 and above both %g, %g", du, du2);
        model_ffn_oai_bw(1.0f, L, 1.0f, &dg, &du);              // u = +7 exactly: passes
        model_ffn_oai_bw(1.0f, above, 1.0f, &dg2, &du2);
        CHECK(du > 0.0f && du2 == 0.0f, "oai glu up clamp at +7: d u %g at 7, %g one ulp above", du, du2);
        model_ffn_oai_bw(1.0f, -L, 1.0f, &dg, &du);             // u = -7 exactly: passes, d g sees y + 1 = -6
        model_ffn_oai_bw(1.0f, below_neg, 1.0f, &dg2, &du2);
        CHECK(du > 0.0f && du2 == 0.0f && dg < 0.0f && dg == dg2,
              "oai glu up clamp at -7: d u %g at -7, %g one ulp below; d g %g, %g", du, du2, dg, dg2);
        printf("ok: gpt-oss clamped GLU adjoint matches central differences off the clamps (worst %.2e); "
               "the clamps pass the gradient at g = 7 and u = +-7 and stop it one ulp beyond\n", worst_oai);
    }

    // ---- the xIELU piece counter past INT_MAX (R8.27): the accumulator the
    // backward calls, started at INT_MAX in each piece, one input each
    {
        int64_t pc[3] = { INT_MAX, INT_MAX, INT_MAX };
        const float eps = -1e-6f;
        xielu_piece_count(pc, -1.0f, eps);    // below eps
        xielu_piece_count(pc, -1e-7f, eps);   // eps..0
        xielu_piece_count(pc, 0.0f, eps);     // 0 is the middle piece too
        xielu_piece_count(pc, 1.0f, eps);     // above 0
        char line[128];
        xielu_pieces_line(line, sizeof line, pc);
        CHECK(pc[0] == (int64_t)INT_MAX + 1 && pc[1] == (int64_t)INT_MAX + 2 &&
              pc[2] == (int64_t)INT_MAX + 1, "xielu piece counts wrapped or misfiled: %s", line);
        CHECK(!strcmp(line, "2147483648 below eps, 2147483649 in eps..0, 2147483648 above 0"),
              "xielu piece line does not report a count past INT_MAX: %s", line);
        printf("ok: xielu piece counts pass INT_MAX (%s)\n", line);
    }

    // ---- xIELU's derivative (R8.27) against central differences of the
    // forward's own xielu(), with effective parameters as the loader leaves
    // them: the three pieces (x > 0; x < eps; eps <= x <= 0, where min(x, eps)
    // is constant) away from where they meet, the middle piece's interior on
    // the two wide-eps sets, and the meeting points themselves. x = 0 and
    // x = eps both take the forward's middle branch (x > 0 is false, x < eps
    // is false), so the backward must give that piece's b - an there; at 0
    // the pieces' derivatives differ (b - an against b), and taking the other
    // one would train against a function serving does not compute.
    {
        const float P[3][4] = {   // an, ap, b, eps
            { 1.19463f, 0.8f, 0.5f, -1e-6f },
            { 2.85f, 3.05f, 0.35f, -0.02f },
            { 0.9f, 0.05f, 0.6f, -0.02f },
        };
        double worst = 0;
        int mid_pts = 0;
        for (int k = 0; k < 3; k++) {
            float an = P[k][0], ap = P[k][1], b = P[k][2], eps = P[k][3];
            const double h = 1e-3;
            for (int j = -600; j <= 600; j++) {
                double x = j * 0.01;
                // a central difference across a meeting point is neither piece's derivative
                if (fabs(x) < 2 * h || fabs(x - eps) < 2 * h) continue;
                double fd = ((double)model_xielu((float)(x + h), an, ap, b, eps) -
                             (double)model_xielu((float)(x - h), an, ap, b, eps)) / (2 * h);
                double d = model_xielu_deriv((float)x, an, ap, b, eps);
                double err = fabs(fd - d) / fmax(1.0, fabs(fd));
                if (err > worst) worst = err;
                if (x < 0 && x > eps) mid_pts++;
                CHECK(err < 2e-3, "xielu'(%.2f; an %g ap %g b %g eps %g) = %.6f, central difference %.6f",
                      x, an, ap, b, eps, d, fd);
            }
            float at0 = model_xielu_deriv(0.0f, an, ap, b, eps);
            float ateps = model_xielu_deriv(eps, an, ap, b, eps);
            CHECK(at0 == b - an, "xielu'(0) = %g, the middle piece's b - an is %g", at0, b - an);
            CHECK(ateps == b - an, "xielu'(eps) = %g, the middle piece's b - an is %g", ateps, b - an);
            // and the forward took that branch there: f(0) is the middle piece's expm1(eps) * an
            CHECK(model_xielu(0.0f, an, ap, b, eps) == expm1f(eps) * an,
                  "xielu(0) is not the middle branch's value");
        }
        CHECK(mid_pts > 0, "no central difference landed inside eps < x < 0");
        printf("ok: xielu' matches central differences, worst rel err %.2e (%d inside eps..0); "
               "xielu'(0) and xielu'(eps) are the middle piece's b - an\n", worst, mid_pts);
    }

    // ---- determinism: two runs, byte-identical grads and bit-equal loss
    double l1 = run_backward(&m, toks);
    if (m.ffn_act == ACT_XIELU) {
        // R8.27: the backward's xIELU pre-activations, by piece, so a gate that
        // passes is not passing on one piece alone. At the published eps
        // (-1e-6) the middle piece is too narrow to catch any; a fixture with
        // a wider eps (make-test-model.py --apertus WIDE) must feed it.
        const int64_t *pc = m.train_xielu_pieces;
        bool wide = false;
        for (int l = 0; l < m.n_layer; l++) wide = wide || m.xielu_eps[l] < -1e-4f;
        char line[128];
        xielu_pieces_line(line, sizeof line, pc);
        printf("lora-grad: xielu pre-activations by piece: %s\n", line);
        CHECK(pc[0] > 0 && pc[2] > 0 && (!wide || pc[1] > 0), "an xielu piece saw no input (%s)", line);
    }
    // the positive control for the serve check above: a training step leaves state the check sees
    CHECK(model_has_training_state(&m), "a backward left no training state the check can see");
    // snapshot every grad buffer
    enum { MAX_BUF = 128 };
    float *snap[MAX_BUF]; int snap_n[MAX_BUF]; int nsnap = 0;
    int lay[MAX_BUF], slo[MAX_BUF], whi[MAX_BUF];
    for (int l = 0; l < m.n_layer; l++)
        for (int s = 0; s < LW_SLOTS; s++)
            for (int w = 0; w < 2; w++) {
                int cnt = 0;
                float *g = model_lora_gradbuf(&m, l, s, w, &cnt);
                if (!g) continue;
                // Fast math can fold a comparison with a NaN into a pass.
                // Inspect every gradient before sampling or computing a cosine.
                for (int k = 0; k < cnt; k++) {
                    if (fp_isfinite(g[k])) continue;
                    fprintf(stderr, "FAIL: nonfinite gradient at layer %d slot %d %c[%d]\n",
                            l, s, w ? 'B' : 'A', k);
                    for (int i = 0; i < nsnap; i++) free(snap[i]);
                    model_free(&m);
                    return 1;
                }
                if (nsnap >= MAX_BUF) continue;
                snap[nsnap] = malloc(sizeof(float) * (size_t)cnt);
                memcpy(snap[nsnap], g, sizeof(float) * (size_t)cnt);
                snap_n[nsnap] = cnt;
                lay[nsnap] = l; slo[nsnap] = s; whi[nsnap] = w;
                nsnap++;
            }
    CHECK(nsnap >= 14, "expected adapters on every slot, saw %d buffers", nsnap);
    double l2 = run_backward(&m, toks);
    CHECK(l1 == l2, "loss not deterministic: %.17g vs %.17g", l1, l2);
    for (int i = 0; i < nsnap; i++) {
        int cnt = 0;
        float *g = model_lora_gradbuf(&m, lay[i], slo[i], whi[i], &cnt);
        CHECK(g && cnt == snap_n[i] &&
              memcmp(g, snap[i], sizeof(float) * (size_t)cnt) == 0,
              "grad buffer %d not byte-deterministic", i);
    }
    printf("ok: loss %.6f, %d grad buffers byte-deterministic across runs\n",
           l1, nsnap);
    // R8.24.1 B (#935): on a fixture in the resident step's scope, the resident
    // step against the per-piece path (RUNNER_TRAIN_RESIDENT=0). Both are
    // host-chain twins over the same device products, so in a T3 build every
    // gradient and the loss agree by bits; this is the case for the shapes the
    // 4B recipe's G1 never takes: the base fixture is Llama's (no Q/K norm,
    // adjacent-pair rope), q8 and prope the same, qk with Q/K norms. A default
    // build's per-piece path keeps host arithmetic of its own: bounded there.
    if (m.train_dev && m.train_res_windows > 0) {
        long w0 = m.train_res_windows;
        putenv("RUNNER_TRAIN_RESIDENT=0");
        double lp = run_backward(&m, toks);
        putenv("RUNNER_TRAIN_RESIDENT=");
        CHECK(m.train_res_windows == w0, "RUNNER_TRAIN_RESIDENT=0 still ran resident");
        size_t diff = 0, tot = 0;
        double worst = 0;
        for (int i = 0; i < nsnap; i++) {
            int cnt = 0;
            const float *g = model_lora_gradbuf(&m, lay[i], slo[i], whi[i], &cnt);
            if (!g || cnt != snap_n[i]) { CHECK(0, "grad buffer %d missing on the per-piece path", i); continue; }
            float mx = 0;
            for (int k = 0; k < cnt; k++) mx = fabsf(snap[i][k]) > mx ? fabsf(snap[i][k]) : mx;
            for (int k = 0; k < cnt; k++, tot++) {
                if (memcmp(&g[k], &snap[i][k], 4)) diff++;
                double e = mx > 0 ? fabs((double)g[k] - (double)snap[i][k]) / mx : 0;
                if (e > worst) worst = e;
            }
        }
#ifdef RUNNER_T3_BUILD
        bool same = diff == 0 && memcmp(&lp, &l1, sizeof lp) == 0;
        CHECK(same, "resident and per-piece differ in a T3 build: %zu of %zu gradients, loss %.17g "
              "against %.17g", diff, tot, l1, lp);
        if (same)
            printf("ok: resident step == per-piece path by bits (T3): %zu gradients and the loss\n", tot);
#else
        bool near = worst <= 1e-3 && fabs(lp - l1) <= 1e-4 * fabs(l1);
        CHECK(near, "resident and per-piece: worst gradient gap %.3g of its buffer's largest, loss "
              "%.17g against %.17g", worst, l1, lp);
        if (near)
            printf("ok: resident step against the per-piece path (default build, bounded): %zu of %zu "
                   "gradients differ, worst %.3g of the buffer's largest\n", diff, tot, worst);
#endif
        run_backward(&m, toks);   // the checks below read the resident step's gradients
    }
    // R8.24.1 B R3: a resident step's head on the device against the host's
    // (RUNNER_TRAIN_RES_HEAD=0), on a weight pattern that makes many runs of
    // scored rows: rounds of 5 rows over the 14 positions, scored and unscored
    // rows alternating in the first round, a second round with no scored row,
    // a weight of 0.5 and one of -0.25 (DPO's sign), and the last position,
    // which no window scores. The head's rows are gathered and scattered by
    // runs, so this is where a run's offset would show. T3: every gradient and
    // the loss by bits; a default build's host head keeps its own arithmetic
    // (the C library's exp under fast math): bounded there.
    if (m.train_dev && m.train_res_windows > 0) {
        static const float W[T - 1] = { 1, 0, 0.5f, 0, 1,  0, 0, 0, 0, 0,  0, -0.25f, 1 };
        const char *rows_was = getenv("RUNNER_TRAIN_ROWS");
        static char rows_env[64];   // putenv keeps the pointer on POSIX: static, not the stack
        snprintf(rows_env, sizeof rows_env, "RUNNER_TRAIN_ROWS=%s", rows_was ? rows_was : "");
        putenv("RUNNER_TRAIN_ROWS=5");
        long h0 = m.train_res_head_windows;
        double ld = 0, lh = 0;
        model_lora_grad_zero(&m);
        bool okd = model_lora_backward_w(&m, toks, T, W, &ld);
        long h1 = m.train_res_head_windows;
        float *hd[MAX_BUF];
        for (int i = 0; i < nsnap; i++) {
            int cnt = 0;
            const float *g = model_lora_gradbuf(&m, lay[i], slo[i], whi[i], &cnt);
            hd[i] = malloc(sizeof(float) * (size_t)snap_n[i]);
            if (g && cnt == snap_n[i]) memcpy(hd[i], g, sizeof(float) * (size_t)cnt);
            else memset(hd[i], 0, sizeof(float) * (size_t)snap_n[i]);
        }
        putenv("RUNNER_TRAIN_RES_HEAD=0");
        model_lora_grad_zero(&m);
        bool okh = model_lora_backward_w(&m, toks, T, W, &lh);
        putenv("RUNNER_TRAIN_RES_HEAD=");
        putenv(rows_env);
        CHECK(okd && okh, "the weighted backward failed (device head %d, host head %d)", okd, okh);
        CHECK(h1 == h0 + 1 && m.train_res_head_windows == h1, "the device head ran %ld times, then "
              "%ld under RUNNER_TRAIN_RES_HEAD=0", h1 - h0, m.train_res_head_windows - h1);
        size_t diff = 0, tot = 0;
        double worst = 0;
        for (int i = 0; i < nsnap; i++) {
            int cnt = 0;
            const float *g = model_lora_gradbuf(&m, lay[i], slo[i], whi[i], &cnt);
            if (!g || cnt != snap_n[i]) { CHECK(0, "grad buffer %d missing on the host head", i); free(hd[i]); continue; }
            float mx = 0;
            for (int k = 0; k < cnt; k++) mx = fabsf(g[k]) > mx ? fabsf(g[k]) : mx;
            for (int k = 0; k < cnt; k++, tot++) {
                if (memcmp(&g[k], &hd[i][k], 4)) diff++;
                double e = mx > 0 ? fabs((double)g[k] - (double)hd[i][k]) / mx : 0;
                if (e > worst) worst = e;
            }
            free(hd[i]);
        }
#ifdef RUNNER_T3_BUILD
        bool hsame = diff == 0 && memcmp(&ld, &lh, sizeof ld) == 0;
        CHECK(hsame, "the device head and the host's differ in a T3 build: %zu of %zu gradients, "
              "loss %.17g against %.17g", diff, tot, ld, lh);
        if (hsame)
            printf("ok: device head == host head by bits (T3), many runs and an empty round: %zu "
                   "gradients and the loss %.6f\n", tot, ld);
#else
        bool hnear = worst <= 1e-3 && fabs(ld - lh) <= 1e-4 * fabs(lh);
        CHECK(hnear, "device head against the host's: worst gradient gap %.3g of its buffer's "
              "largest, loss %.17g against %.17g", worst, ld, lh);
        if (hnear)
            printf("ok: device head against the host head (default build, bounded), many runs and an "
                   "empty round: %zu of %zu gradients differ, worst %.3g\n", diff, tot, worst);
#endif
        run_backward(&m, toks);   // the checks below read the resident step's gradients
    }
    // R8.24.1 B R4: the step's optimizer on the device (model_lora_res_adam_step)
    // against the host's (model_lora_grad_norms, model_lora_adam_step), two
    // steps each from this adapter and zero moments, every step's gradients
    // its own resident backward's, the device's moments carried on the device
    // between its two. T3: after each step A, B, the moments and the norms by
    // bits. A default build's host step keeps its own arithmetic under
    // -ffast-math, so its second step starts from other bits of A and B and
    // its gradients differ in their last bits, which Adam's normalization
    // magnifies where a gradient is small: bounded there on the first step
    // alone, where both take the same inputs (A and B within 2^-20 (|th| +
    // lr), as B7's twin gate bounds one update, the moments within 2^-16 of
    // the largest, the norms within 1e-12 relative); the second is reported.
    // Then, on the device's state, a gradient made NaN on the device
    // (RUNNER_TEST_TRAIN_RES_NAN) fails the step (-2) with nothing changed: A,
    // B and the device's moments keep their bytes.
    if (m.train_dev && m.train_res_windows > 0) {
        const float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, ae = 1e-8f, wd = 0.01f;
        const char *zf = "test-lora-grad-r4-zero.optim", *mf = "test-lora-grad-r4.optim";
        size_t zn = 0, mn[2][2] = {{0}};   // [path][step]
        unsigned char *z = r4_moments(&m, zf, &zn);   // before any step: zeros
        CHECK(z != NULL, "R4: cannot write the moments to %s", zf);
        float *p0[MAX_BUF], *pp[2][2][MAX_BUF];      // A and B after [path][step]
        for (int i = 0; i < nsnap; i++) {
            int cnt = 0;
            const float *th = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
            p0[i] = malloc(sizeof(float) * (size_t)snap_n[i]);
            for (int a = 0; a < 4; a++) pp[a / 2][a % 2][i] = malloc(sizeof(float) * (size_t)snap_n[i]);
            memcpy(p0[i], th, sizeof(float) * (size_t)snap_n[i]);
        }
        unsigned char *mo[2][2] = {{ NULL, NULL }, { NULL, NULL }};
        double gn[2][2][2] = {{{0}}};   // [path][step][max, mean]
        long a0 = m.train_res_adam_steps;
        for (int path = 1; z && path >= 0; path--) {   // 1 the host's, then 0 the device's
            for (int i = 0; i < nsnap; i++) {
                int cnt = 0;
                memcpy(model_lora_param(&m, lay[i], slo[i], whi[i], &cnt), p0[i],
                       sizeof(float) * (size_t)snap_n[i]);
            }
            CHECK(r4_moments_set(&m, zf), "R4: cannot read the zero moments back");
            for (int s = 1; s <= 2; s++) {
                run_backward(&m, toks);
                double *g = gn[path][s - 1];
                if (path == 0) {
                    int r = model_lora_res_adam_step(&m, 1.0f, lr, b1, b2, ae, wd, s, &g[0], &g[1]);
                    CHECK(r == 1, "R4: the device optimizer's step %d returned %d", s, r);
                } else {
                    CHECK(model_lora_grad_norms(&m, &g[0], &g[1]) &&
                          model_lora_adam_step(&m, lr, b1, b2, ae, wd, s), "R4: the host's step %d failed", s);
                }
                for (int i = 0; i < nsnap; i++) {
                    int cnt = 0;
                    memcpy(pp[path][s - 1][i], model_lora_param(&m, lay[i], slo[i], whi[i], &cnt),
                           sizeof(float) * (size_t)snap_n[i]);
                }
                // the moments as a checkpoint writes them (the device's pulled back for it)
                mo[path][s - 1] = r4_moments(&m, mf, &mn[path][s - 1]);
                CHECK(mo[path][s - 1] != NULL, "R4: cannot write the moments after path %d step %d", path, s);
            }
        }
        CHECK(m.train_res_adam_steps == a0 + 2, "R4: the device optimizer ran %ld steps, not 2",
              m.train_res_adam_steps - a0);
        // the two paths after each step: A and B, then the moments
        size_t pdiff[2] = { 0, 0 }, mdiff[2] = { 0, 0 }, ptot = 0;
        double pworst[2] = { 0, 0 }, mworst[2] = { 0, 0 };
        bool msize = true;
        for (int k = 0; k < 2; k++) {
            for (int i = 0; i < nsnap; i++)
                for (int j = 0; j < snap_n[i]; j++) {
                    float d = pp[0][k][i][j], h = pp[1][k][i][j];
                    if (memcmp(&d, &h, 4)) pdiff[k]++;
                    double e = fabs((double)d - (double)h) / (0x1p-20 * (fabs((double)h) + lr));
                    if (!(e <= pworst[k])) pworst[k] = e;   // a NaN makes it worst
                    if (!k) ptot++;
                }
            bool ms = mo[0][k] && mo[1][k] && mn[0][k] == mn[1][k] && mn[0][k] % 4 == 0;
            CHECK(ms, "R4: the two paths' moments differ in size after step %d (%zu, %zu)", k + 1,
                  mn[0][k], mn[1][k]);
            msize = msize && ms;
            double mmax = 0;
            for (size_t j = 0; ms && j < mn[0][k]; j += 4) {   // the headers are equal ints either way
                float d, h;
                memcpy(&d, mo[0][k] + j, 4);
                memcpy(&h, mo[1][k] + j, 4);
                if (memcmp(&d, &h, 4)) mdiff[k]++;
                if (fabs((double)h) > mmax) mmax = fabs((double)h);
            }
            for (size_t j = 0; ms && mmax > 0 && j < mn[0][k]; j += 4) {
                float d, h;
                memcpy(&d, mo[0][k] + j, 4);
                memcpy(&h, mo[1][k] + j, 4);
                double e = fabs((double)d - (double)h) / (0x1p-16 * mmax);
                if (!(e <= mworst[k])) mworst[k] = e;
            }
        }
#ifdef RUNNER_T3_BUILD
        bool osame = !pdiff[0] && !pdiff[1] && !mdiff[0] && !mdiff[1] && msize &&
                     !memcmp(gn[0], gn[1], sizeof gn[0]);
        CHECK(osame, "R4: the device optimizer and the host's differ in a T3 build: parameters %zu and "
              "%zu of %zu after steps 1 and 2, moments %zu and %zu, step 2's norms %.17g/%.17g and "
              "%.17g/%.17g", pdiff[0], pdiff[1], ptot, mdiff[0], mdiff[1], gn[0][1][0], gn[1][1][0],
              gn[0][1][1], gn[1][1][1]);
        if (osame)
            printf("ok: device optimizer == host optimizer by bits (T3), after each of two steps: %zu "
                   "parameters, the moments and the norms\n", ptot);
#else
        double nrel = 0;   // step 1's norms, from the same gradients
        for (int q = 0; q < 2; q++) {
            double e = fabs(gn[0][0][q] - gn[1][0][q]) / (fabs(gn[1][0][q]) + 1e-300);
            if (!(e <= nrel)) nrel = e;
        }
        bool onear = pworst[0] <= 1.0 && mworst[0] <= 1.0 && nrel <= 1e-12 && msize;
        CHECK(onear, "R4: the device optimizer against the host's after step 1: parameters %.3g, "
              "moments %.3g of their bounds, norms %.3g relative", pworst[0], mworst[0], nrel);
        if (onear)
            printf("ok: device optimizer against the host optimizer (default build), step 1 bounded: "
                   "%zu of %zu parameters differ, worst %.3g of the bound, %zu moments differ, norms "
                   "%.3g relative; step 2 (other inputs, reported): %zu differ, %.3g of the bound\n",
                   pdiff[0], ptot, pworst[0], mdiff[0], nrel, pdiff[1], pworst[1]);
#endif
        // the planted NaN, on the device's state (its moments the run's): in
        // both copies, in the host's alone (the host's norms catch it) and in
        // the device's alone (the device's finite check does)
        CHECK(m.train_opt_dev, "R4: the device does not hold the moments after its steps");
        static char nan_env[3][40] = { "RUNNER_TEST_TRAIN_RES_NAN=3", "RUNNER_TEST_TRAIN_RES_NAN=3:host",
                                       "RUNNER_TEST_TRAIN_RES_NAN=3:device" };
        static char nan_off[] = "RUNNER_TEST_TRAIN_RES_NAN=";
        static const char *const nan_where[3] = { "both copies", "the host's copy", "the device's copy" };
        unsigned char *before = NULL, *after = NULL;
        for (int v = 0; v < 3; v++) {
            size_t bn = 0, an = 0;
            free(before); free(after);
            m.train_opt_host_old = true;   // read the device's moments, not the host's copies
            before = r4_moments(&m, mf, &bn);
            run_backward(&m, toks);
            putenv(nan_env[v]);
            double gx = 0, gm = 0;
            int r = model_lora_res_adam_step(&m, 1.0f, lr, b1, b2, ae, wd, 3, &gx, &gm);
            putenv(nan_off);
            CHECK(r == -2, "R4: a NaN gradient in %s returned %d, not -2", nan_where[v], r);
            size_t nchg = 0;
            for (int i = 0; i < nsnap; i++) {
                int cnt = 0;
                const float *th = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                if (memcmp(th, pp[0][1][i], sizeof(float) * (size_t)snap_n[i])) nchg++;
            }
            m.train_opt_host_old = true;
            after = r4_moments(&m, mf, &an);
            bool kept = r == -2 && before && after && an == bn && !memcmp(before, after, bn) && nchg == 0;
            CHECK(kept, "R4: the failed step (NaN in %s) changed %zu parameter buffers or the device's "
                  "moments", nan_where[v], nchg);
            if (kept)
                printf("ok: a NaN gradient in %s fails the step with nothing changed (A, B and the "
                       "device's moments)\n", nan_where[v]);
        }
        // back to this adapter and zero moments for the checks below
        for (int i = 0; i < nsnap; i++) {
            int cnt = 0;
            memcpy(model_lora_param(&m, lay[i], slo[i], whi[i], &cnt), p0[i], sizeof(float) * (size_t)snap_n[i]);
            free(p0[i]);
            for (int a = 0; a < 4; a++) free(pp[a / 2][a % 2][i]);
        }
        CHECK(r4_moments_set(&m, zf), "R4: cannot read the zero moments back");
        free(z); free(before); free(after);
        for (int a = 0; a < 4; a++) free(mo[a / 2][a % 2]);
        remove(zf);
        remove(mf);
        run_backward(&m, toks);
    }
    // RUNNER_GRAD_DUMP=FILE: the loss, then per buffer its layer, slot, side
    // (0 A, 1 B) and count as int32 and its gradients as float32, for
    // tests/test_deltanet_autograd.py
    const char *dump = getenv("RUNNER_GRAD_DUMP");
    if (dump) {
        FILE *f = fopen(dump, "wb");
        CHECK(f != NULL, "cannot write RUNNER_GRAD_DUMP %s", dump);
        if (f) {
            fwrite(&l1, sizeof l1, 1, f);
            for (int i = 0; i < nsnap; i++) {
                int32_t h[4] = { lay[i], slo[i], whi[i], snap_n[i] };
                fwrite(h, sizeof h, 1, f);
                fwrite(snap[i], sizeof(float), (size_t)snap_n[i], f);
            }
            CHECK(fclose(f) == 0, "cannot write RUNNER_GRAD_DUMP %s", dump);
        }
    }

    // ---- finite differences on sampled coordinates of every buffer
    double worst = 0, cos_num = 0, cos_a = 0, cos_f = 0;
    char worst_at[160] = "none";
    int checked = 0, unresolved = 0;
    for (int i = 0; i < nsnap; i++) {
        int cnt = 0;
        float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
        CHECK(theta != NULL, "param buffer missing for grad buffer %d", i);
        if (!theta) continue;
        int coords[3] = { 0, cnt / 2, cnt - 1 };
        for (int c = 0; c < 3; c++) {
            int k = coords[c];
            float save = theta[k];
            // eps large enough to average across the f16 rounding of the
            // cached K/V rows the loss actually flows through (the forward
            // quantizes v/k to ~5e-4 relative; a step well above that sees
            // the smooth loss, a smaller one sees the staircase)
            // RUNNER_FD_EPS overrides the step for curved losses: a wrong
            // adjoint stays wrong as eps grows, FD noise shrinks toward it
            float eps = getenv("RUNNER_FD_EPS") ? (float)atof(getenv("RUNNER_FD_EPS")) : 1e-2f;
            theta[k] = save + eps;
            double lp = run_backward(&m, toks);
            theta[k] = save - eps;
            double lm = run_backward(&m, toks);
            theta[k] = save;
            double fd = (lp - lm) / (2.0 * (double)eps);
            double an = (double)snap[i][k];
            // two-scale escape: the f16-KV rounding staircases the finite
            // difference non-monotonically in eps (probed: fd oscillates
            // AROUND the analytic value and converges to it as eps grows —
            // a real jacobian bias would persist instead). A coordinate that
            // misses at the small step gets one retry at 8x, where the
            // staircase averages out.
            if (fabs(fd - an) > 1e-2 &&
                fabs(fd - an) > 0.05 * (fabs(an) > fabs(fd) ? fabs(an)
                                                            : fabs(fd))) {
                float e2 = 8.0f * eps;
                theta[k] = save + e2;
                lp = run_backward(&m, toks);
                theta[k] = save - e2;
                lm = run_backward(&m, toks);
                theta[k] = save;
                double fd8 = (lp - lm) / (2.0 * (double)e2);
                // a finite difference that does not agree with itself across
                // the two steps has not converged on this coordinate (the
                // staircase, amplified by sandwich norms on the muse fixture):
                // it is counted as unresolved, never compared. One that agrees
                // with itself and still misses the analytic value is a real
                // failure. The directional check below is the noise-free
                // arbiter for both.
                double m2 = fabs(fd) > fabs(fd8) ? fabs(fd) : fabs(fd8);
                if (fabs(fd - fd8) > 1e-2 && fabs(fd - fd8) > 0.05 * m2) {
                    unresolved++;
                    continue;
                }
                fd = fd8;
            }
            double mag = fabs(fd) > fabs(an) ? fabs(fd) : fabs(an);
            double rel = mag > 0.02 ? fabs(fd - an) / mag : fabs(fd - an);
            if (rel > worst && fabs(fd - an) > 1e-2) {
                worst = rel;
                snprintf(worst_at, sizeof worst_at, "layer %d slot %d %s[%d]: fd %.6g vs analytic %.6g",
                         lay[i], slo[i], whi[i] ? "B" : "A", k, fd, an);
            }
            // two-sided bound: 5% relative for well-resolved coordinates,
            // or inside the measured FD noise floor for tiny gradients. The
            // floor is REAL and was probed, not assumed: every layer-0
            // parameter's loss path crosses the f16 rounding of layer-1's
            // cached K/V, which staircases the finite difference by up to
            // ~7e-3 absolute at eps=1e-2 — and doubling eps halves the
            // discrepancy while the analytic value stands still, the noise
            // signature. A wrong jacobian term produces O(1) relative error
            // on the LARGE coordinates, which the relative arm still
            // catches; the cosine below guards the aggregate.
            if (stiff && !(rel <= 0.05 || fabs(fd - an) <= 1e-2))
                printf("warn: stiff fixture, layer %d slot %d %s[%d]: fd %g vs analytic %g (rel %.3g)\n",
                       lay[i], slo[i], whi[i] ? "B" : "A", k, fd, an, rel);
            else
            CHECK(rel <= 0.05 || fabs(fd - an) <= 1e-2,
                  "layer %d slot %d %s[%d]: fd %.6g vs analytic %.6g "
                  "(rel %.3g)", lay[i], slo[i], whi[i] ? "B" : "A", k, fd,
                  an, rel);
            cos_num += fd * an; cos_a += an * an; cos_f += fd * fd;
            checked++;
        }
    }
    double cosine = cos_num / (sqrt(cos_a) * sqrt(cos_f) + 1e-30);
    CHECK(fp_isfinite(cosine) && cosine > 0.999, "fd/analytic cosine %.6f over %d coords", cosine,
          checked);
    CHECK(unresolved * 4 <= checked + unresolved,
          "%d of %d coordinates unresolved by the finite difference", unresolved,
          checked + unresolved);
    if (stiff)
        CHECK(cos_num / (sqrt(cos_a) * sqrt(cos_f) + 1e-30) >= 0.999,
              "stiff fixture: gradient cosine below 0.999");
    if (strict)
        CHECK(worst <= 0.005, "strict fixture: worst per-coordinate rel err %.4g above 0.005 (%s)",
              worst, worst_at);
    printf("%s: %d FD coordinates across %d buffers (%d unresolved), worst rel err %.4g, "
           "cosine %.6f\n", g_fail ? "FAIL" : "ok", checked, nsnap, unresolved, worst, cosine);

    // ---- directional derivative over the whole adapter (R8.9.4). The
    // per-coordinate check above rides on the f16 staircase of the cached
    // K/V: its noise is per coordinate and random in sign, so it averages
    // out along a direction that moves thousands of parameters at once,
    // while a wrong jacobian term biases every one of them the same way.
    // Direction: the sign of the analytic gradient on every coordinate above
    // the mean magnitude, so the expected slope is the sum of those
    // magnitudes and the staircase contributes ~sqrt(N) of its per-coordinate
    // noise against a signal of order N. Three steps, all inside the linear
    // regime: thousands of coordinates move at once, so the step per
    // coordinate is tiny (the loss moves by tenths of a percent); each must land
    // within 2% of the analytic slope.
    {
        double sum_abs = 0; long n_all = 0;
        for (int i = 0; i < nsnap; i++)
            for (int k = 0; k < snap_n[i]; k++) { sum_abs += fabs(snap[i][k]); n_all++; }
        double thresh = n_all ? sum_abs / (double)n_all : 0;
        double expect = 0; long n_sel = 0;
        for (int i = 0; i < nsnap; i++)
            for (int k = 0; k < snap_n[i]; k++)
                if (fabs(snap[i][k]) > thresh) { expect += fabs(snap[i][k]); n_sel++; }
        // R8.9.6: two smaller steps for the stiff fixtures (per-layer
        // embeddings and a weightless V norm over near-zero rows curve the
        // loss hard along thousands of coordinates); a wrong term is a bias
        // no step removes, so the best-of-five rule is not loosened
        const float steps[6] = { 5e-6f, 1e-5f, 2e-5f, 5e-5f, 1e-4f, 2e-4f };
        double best = 1.0;
        for (int si = 0; si < 6; si++) {
            float e = steps[si];
            for (int sign = 1; sign >= -1; sign -= 2) {
                for (int i = 0; i < nsnap; i++) {
                    int cnt = 0;
                    float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                    for (int k = 0; theta && k < cnt; k++)
                        if (fabs(snap[i][k]) > thresh)
                            theta[k] += (float)sign * e * (snap[i][k] > 0 ? 1.0f : -1.0f);
                }
                double lv = run_backward(&m, toks);
                if (sign == 1) cos_num = lv; else cos_f = lv;   // reuse as lp/lm
                for (int i = 0; i < nsnap; i++) {
                    int cnt = 0;
                    float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                    for (int k = 0; theta && k < cnt; k++)
                        if (fabs(snap[i][k]) > thresh)
                            theta[k] -= (float)sign * e * (snap[i][k] > 0 ? 1.0f : -1.0f);
                }
            }
            double slope = (cos_num - cos_f) / (2.0 * (double)e);
            double rel = expect > 0 ? fabs(slope - expect) / expect : 0;
            if (rel < best) best = rel;
            printf("ok: directional eps %g: fd %.6g vs analytic %.6g (rel %.5f, %ld coords)\n",
                   (double)e, slope, expect, rel, n_sel);
        }
        // the smallest step is inside the linear regime on every fixture
        // measured (the larger ones show the loss's curvature, which grows
        // with the sandwich norms); a wrong jacobian term is a bias that no
        // step removes, so the best of the three must sit within 1%
        CHECK(best <= 0.01, "directional derivative: best agreement %.4f is outside 1%%", best);
    }

    // ---- exact zeros (mode "slots"): a backward that drops a term leaves
    // the coordinates only that term reached at exactly 0 (the qwen35
    // attention gate's rows of the fused Q adapter; the ssm_alpha slot when
    // the decay's gradient is lost), and both directional checks below are
    // blind there: the sign direction skips them and a random one lets them
    // cancel. A correct backward is exactly 0 only where the loss does not
    // depend on the coordinate, and then the loss does not move at all, the
    // f16 staircase included. Up to three zeros per buffer are probed.
    for (int i = 0; slots && i < nsnap; i++) {
        int cnt = 0, probed = 0;
        float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
        for (int k = 0; theta && k < snap_n[i] && probed < 3; k++) {
            if (snap[i][k] != 0.0f) continue;
            if (probed++ && k != snap_n[i] - 1 && k % 7) continue;
            float save = theta[k];
            theta[k] = save + 1e-2f;
            double lp = run_backward(&m, toks);
            theta[k] = save - 1e-2f;
            double lm = run_backward(&m, toks);
            theta[k] = save;
            double fd = (lp - lm) / 2e-2;
            CHECK(fabs(fd) <= 1e-5, "layer %d slot %d %s[%d]: analytic gradient exactly 0 "
                  "where the loss moves (fd %.3g)", lay[i], slo[i], whi[i] ? "B" : "A", k, fd);
        }
    }

    // ---- per-slot directional derivatives (mode "slots")
    for (int sl = 0; slots && sl < LW_SLOTS; sl++) {
        double expect = 0;
        long n_sel = 0;
        for (int i = 0; i < nsnap; i++)
            if (slo[i] == sl)
                for (int k = 0; k < snap_n[i]; k++) { expect += fabs(snap[i][k]); n_sel++; }
        if (!n_sel) continue;
        // up to 1e-2: the small slots (ssm_beta, ssm_alpha: slopes near 0.3)
        // move the loss by too little at 1e-4 to clear its float rounding
        const float steps[6] = { 1e-4f, 2e-4f, 5e-4f, 1e-3f, 2e-3f, 5e-3f };
        double best = 1e9, best_fd = 0;
        for (int si = 0; si < 6; si++) {
            double lv[2];
            for (int sg = 0; sg < 2; sg++) {
                float e = sg ? -steps[si] : steps[si];
                for (int i = 0; i < nsnap; i++) {
                    if (slo[i] != sl) continue;
                    int cnt = 0;
                    float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                    for (int k = 0; theta && k < cnt; k++)
                        theta[k] += e * (snap[i][k] > 0 ? 1.0f : snap[i][k] < 0 ? -1.0f : 0.0f);
                }
                lv[sg] = run_backward(&m, toks);
                for (int i = 0; i < nsnap; i++) {
                    if (slo[i] != sl) continue;
                    int cnt = 0;
                    float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                    for (int k = 0; theta && k < cnt; k++)
                        theta[k] -= e * (snap[i][k] > 0 ? 1.0f : snap[i][k] < 0 ? -1.0f : 0.0f);
                }
            }
            double fd = (lv[0] - lv[1]) / (2.0 * (double)steps[si]);
            double mag = fabs(fd) > expect ? fabs(fd) : expect;
            double rel = mag > 0 ? fabs(fd - expect) / mag : 0;
            if (rel < best) { best = rel; best_fd = fd; }
        }
        printf("ok: slot %d direction: fd %.6g vs analytic %.6g (rel %.5f, %ld coords)\n",
               sl, best_fd, expect, best, n_sel);
        CHECK(best <= 0.02, "slot %d: directional derivative off by %.4f (fd %.6g, analytic %.6g)",
              sl, best, best_fd, expect);
        // and along a fixed +-1 direction that does not come from the
        // gradient: the sign direction above is empty where a backward
        // leaves a slot's gradient at zero (a dropped term), and passes it.
        // The bound is the slot's L1 gradient norm, the scale of the slope
        // along the sign direction.
        double best2 = 1e9, fd2b = 0, an2 = 0;
        for (int si = 0; si < 6; si++) {
            double lv[2];
            an2 = 0;
            for (int sg = 0; sg < 2; sg++) {
                uint64_t r = 0x9E3779B97F4A7C15ull ^ (uint64_t)(sl + 1);
                float e = sg ? -steps[si] : steps[si];
                for (int i = 0; i < nsnap; i++) {
                    if (slo[i] != sl) continue;
                    int cnt = 0;
                    float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                    for (int k = 0; theta && k < cnt; k++) {
                        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                        float dk = (r >> 63) ? 1.0f : -1.0f;
                        theta[k] += e * dk;
                        if (sg == 0) an2 += (double)snap[i][k] * dk;
                    }
                }
                lv[sg] = run_backward(&m, toks);
                r = 0x9E3779B97F4A7C15ull ^ (uint64_t)(sl + 1);
                for (int i = 0; i < nsnap; i++) {
                    if (slo[i] != sl) continue;
                    int cnt = 0;
                    float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                    for (int k = 0; theta && k < cnt; k++) {
                        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                        theta[k] -= e * ((r >> 63) ? 1.0f : -1.0f);
                    }
                }
            }
            double fd = (lv[0] - lv[1]) / (2.0 * (double)steps[si]);
            double scale = expect > 0 ? expect : fabs(fd);
            double rel = scale > 0 ? fabs(fd - an2) / scale : 0;
            if (rel < best2) { best2 = rel; fd2b = fd; }
        }
        printf("ok: slot %d random direction: fd %.6g vs analytic %.6g (off %.5f of |g|_1)\n",
               sl, fd2b, an2, best2);
        CHECK(best2 <= 0.02, "slot %d: random-direction derivative off by %.4f of |g|_1 "
              "(fd %.6g, analytic %.6g)", sl, best2, fd2b, an2);
    }

    // #935 (R8.24.1 B): a freed training context holds no device plane. The
    // resident step's planes (tape, K/V rows, dx, the round's and the
    // backward's planes, the frozen norm copies) were never freed, so a process
    // that trained, freed the model and trained again kept them on the device.
    // The checks above ran many steps, some on the per-piece path, in this
    // context: free it (nothing held), then twice a fresh context and one step
    // each: the same bytes both times (the positive control: the count sees
    // the planes), and nothing after each free.
    if (m.train_dev) {
        size_t held0 = gpu_train_scratch_bytes(), held[2] = { 0, 0 }, freed[3];
        gpu_train_free(&m);
        freed[0] = gpu_train_scratch_bytes();
        for (int k = 0; k < 2; k++) {
            bool again = gpu_train_init(&m);
            CHECK(again, "the training context did not start again (%d)", k + 1);
            m.train_dev = true;
            if (again) run_backward(&m, toks);
            held[k] = gpu_train_scratch_bytes();
            gpu_train_free(&m);
            freed[k + 1] = gpu_train_scratch_bytes();
        }
        CHECK(freed[0] == 0 && freed[1] == 0 && freed[2] == 0, "a freed training context still "
              "holds device planes: %zu, %zu, %zu bytes", freed[0], freed[1], freed[2]);
        CHECK(held0 > 0 && held[0] > 0 && held[1] == held[0], "the planes one step holds: %zu in "
              "a fresh context, %zu in the next", held[0], held[1]);
        printf("lora-grad: device planes %zu bytes after the checks, %zu after the free; a fresh "
               "context's step %zu then %zu, %zu and %zu after each free\n", held0, freed[0],
               held[0], held[1], freed[1], freed[2]);
    }
    // ---- R4.50.3: the live control on a full-width QK norm (olmo2). The checks above must be able to fail on the
    // mistake a port of this norm would make: its ADJOINT taken per head while the forward normalises the whole
    // projection (model_t.test_qk_bw_per_head, TEST-ONLY, set here and nowhere else; the forward and so the loss are
    // unchanged by it). Along the mutated gradient's own sign direction, the q and k slots' finite differences must
    // miss it by more than the 2% the per-slot check above holds the real gradient to.
    if (m.qk_norm_full && !kvf32)
        printf("skip: the live control needs the kvf32 mode (f16 rows blur the k slot's slope by about 1%%)\n");
    if (m.qk_norm_full && kvf32) {
        const int qk_slots[2] = { LW_Q, LW_K };
        m.test_qk_bw_per_head = true;
        run_backward(&m, toks);
        float *mut[MAX_BUF] = { 0 };
        for (int i = 0; i < nsnap; i++) {
            if (slo[i] != LW_Q && slo[i] != LW_K) continue;
            int cnt = 0;
            const float *g = model_lora_gradbuf(&m, lay[i], slo[i], whi[i], &cnt);
            mut[i] = g && cnt == snap_n[i] ? malloc(sizeof(float) * (size_t)cnt) : NULL;
            if (mut[i]) memcpy(mut[i], g, sizeof(float) * (size_t)cnt);
            CHECK(mut[i] != NULL, "live control: grad buffer %d missing", i);
        }
        m.test_qk_bw_per_head = false;
        for (int qs = 0; qs < 2; qs++) {
            const int sl = qk_slots[qs];
            double expect = 0;
            for (int i = 0; i < nsnap; i++)
                if (slo[i] == sl && mut[i])
                    for (int k = 0; k < snap_n[i]; k++) expect += fabs(mut[i][k]);
            const float steps[6] = { 1e-4f, 2e-4f, 5e-4f, 1e-3f, 2e-3f, 5e-3f };
            double best = 1e9, best_fd = 0;
            for (int si = 0; si < 6; si++) {
                double lv[2];
                for (int sg = 0; sg < 2; sg++) {
                    float e = sg ? -steps[si] : steps[si];
                    for (int pass = 0; pass < 2; pass++) {   // 0: step out and score, 1: step back
                        for (int i = 0; i < nsnap; i++) {
                            if (slo[i] != sl || !mut[i]) continue;
                            int cnt = 0;
                            float *theta = model_lora_param(&m, lay[i], slo[i], whi[i], &cnt);
                            for (int k = 0; theta && k < cnt; k++)
                                theta[k] += (pass ? -e : e) *
                                            (mut[i][k] > 0 ? 1.0f : mut[i][k] < 0 ? -1.0f : 0.0f);
                        }
                        if (!pass) lv[sg] = run_backward(&m, toks);
                    }
                }
                double fd = (lv[0] - lv[1]) / (2.0 * (double)steps[si]);
                double mag = fabs(fd) > expect ? fabs(fd) : expect;
                double rel = mag > 0 ? fabs(fd - expect) / mag : 0;
                if (rel < best) { best = rel; best_fd = fd; }
            }
            printf("ok: live control (QK-norm adjoint per head), slot %d direction: fd %.6g vs the mutated "
                   "analytic %.6g (rel %.5f, want > 0.02)\n", sl, best_fd, expect, best);
            CHECK(best > 0.02, "live control: slot %d's directional derivative did not catch a per-head QK-norm "
                  "adjoint (rel %.5f, fd %.6g, analytic %.6g)", sl, best, best_fd, expect);
        }
        for (int i = 0; i < nsnap; i++) free(mut[i]);
    }
    for (int i = 0; i < nsnap; i++) free(snap[i]);
    model_free(&m);
    printf(g_fail ? "lora-grad: FAILED\n" : "lora-grad: ok\n");
    return g_fail;
}
