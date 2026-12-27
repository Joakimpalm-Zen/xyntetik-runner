// Memory-placement arithmetic that no fixture can reach: the reservation
// auto-fit (`-c 0` with --reserve-ram/--reserve-vram) and the KV-evicts-weights
// trade note.
//
// This gate exists because the behaviour it covers is unreachable on any
// machine this project is developed on. The auto-fit only runs when a budget is
// tight enough to force the context down, and the per-slot activation head
// alone is 256 MB: on an 8 GB host even a 1% reservation leaves negative room,
// so the branch returns "does not fit" and nothing downstream is exercised. The
// numbers that matter belong to 7B-and-up models on 24 GB cards. Rather than
// pretend a 135M fixture can stand in for that, the arithmetic is fed those
// numbers directly.
//
// The specific regression guarded here is real and is recorded in model.c: the
// reservation is a budget for the SERVER, not for one sequence. Weights are
// uploaded once and shared; the KV cache and activation head are paid PER SLOT.
// Billing both once over-committed a multi-slot server by nearly the slot
// count.
#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>
#include "qsa_score.h"
#include "model.h"
#include "gguf.h"
#include "gpu_tables.h"
#include "gpu.h"       // GPU_AUTO: the fit report takes the load's GPU mode
#include "compat.h"

static int g_fail = 0;
static void ck(int cond, const char *what) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", what); g_fail = 1; }
    else       { fprintf(stderr, "ok: %s\n", what); }
}

#define HEAD ((uint64_t)MODEL_AUTOFIT_HEAD)

// Whatever the auto-fit returns, actually running that many slots at that
// context must fit inside the budget. This is the whole contract.
static int fits(uint64_t budget, uint64_t weights, uint64_t kv_per_tok,
                int n_seq, long long ctx) {
    return weights + HEAD * (uint64_t)n_seq +
           (uint64_t)ctx * kv_per_tok * (uint64_t)n_seq <= budget;
}

// The case from model.c: Qwen2.5-7B, `--reserve-vram 40 --parallel 4 -c 0` on a
// 24 GiB card. 40% of the card is a 10.15 GB reservation; each slot's cache
// measured 1.88 GB at a 32768 context, which is 57,373 bytes per token. The
// weight figure is the remainder implied by the 12.47 GB that was actually
// allocated, not an independent measurement.
#define Q_BUDGET   10150000000ull
#define Q_WEIGHTS   4950000000ull
#define Q_KV_TOK          57373ull
#define Q_TRAIN            32768

static void test_multislot_is_not_billed_once(void) {
    // The bug: size the context as if one slot existed, then run four.
    long long one = model_autofit_tokens(Q_BUDGET, Q_WEIGHTS, HEAD, Q_KV_TOK, 1);
    ck(one > 0, "the single-slot case fits at all");
    long long buggy = model_autofit_clamp(one, Q_TRAIN);
    ck(!fits(Q_BUDGET, Q_WEIGHTS, Q_KV_TOK, 4, buggy),
       "billing one slot and running four overruns the reservation");

    // The fix: four slots, sized for four slots.
    long long four = model_autofit_tokens(Q_BUDGET, Q_WEIGHTS, HEAD, Q_KV_TOK, 4);
    ck(four > 0, "the four-slot case still fits something");
    ck(four < one, "more slots means a smaller window");
    ck(fits(Q_BUDGET, Q_WEIGHTS, Q_KV_TOK, 4,
            model_autofit_clamp(four, Q_TRAIN)),
       "four slots sized for four slots stay inside the reservation");
}

// The contract must hold across the whole space, not just one anecdote.
static void test_budget_is_never_exceeded(void) {
    const uint64_t budgets[] = { 4ull<<30, 10ull<<30, 24ull<<30, 80ull<<30 };
    const uint64_t weights[] = { 1ull<<30, 4ull<<30, 13ull<<30 };
    const uint64_t kvs[]     = { 16384, 57373, 262144 };
    const int      seqs[]    = { 1, 2, 4, 8 };
    int checked = 0, bad = 0;
    for (unsigned b = 0; b < sizeof budgets / sizeof *budgets; b++)
    for (unsigned w = 0; w < sizeof weights / sizeof *weights; w++)
    for (unsigned k = 0; k < sizeof kvs / sizeof *kvs; k++)
    for (unsigned s = 0; s < sizeof seqs / sizeof *seqs; s++) {
        long long fit = model_autofit_tokens(budgets[b], weights[w], HEAD,
                                             kvs[k], seqs[s]);
        if (fit <= 0) continue;            // "does not fit" is a valid answer
        checked++;
        if (!fits(budgets[b], weights[w], kvs[k], seqs[s], fit)) bad++;
    }
    ck(checked > 0, "the sweep reaches the budget-limited regime");
    ck(bad == 0, "no combination is ever sized past its budget");
}

static void test_degenerate_inputs(void) {
    // weights alone blow the budget: no context fits, and it must say so
    // rather than divide its way to a negative or wrap around
    ck(model_autofit_tokens(1ull<<30, 8ull<<30, HEAD, 57373, 1) == 0,
       "a budget smaller than the weights fits nothing");
    // a model with no KV rows of its own must not divide by zero
    ck(model_autofit_tokens(24ull<<30, 4ull<<30, HEAD, 0, 1) == 0,
       "zero KV bytes per token is not a division by zero");
    ck(model_autofit_tokens(24ull<<30, 4ull<<30, HEAD, 57373, 0) ==
       model_autofit_tokens(24ull<<30, 4ull<<30, HEAD, 57373, 1),
       "a slot count below one is treated as one");
}

static void test_clamp(void) {
    ck(model_autofit_clamp(1000000, 8192) == 8192,
       "the trained context is a ceiling");
    ck(model_autofit_clamp(4096, 8192) == 4096,
       "a fitting context is used as-is");
    ck(model_autofit_clamp(10, 8192) == 512,
       "a tiny fit is floored at a usable window");
    ck(model_autofit_clamp(100, 256) == 512,
       "the floor wins over a very small trained context");
}

// The KV-evicts-weights trade note. Same class of blindness: it fires only on a
// partial GPU split that the KV cache caused, which needs a model bigger than
// the card. It is observable in the Linux CUDA host stress-context artifacts under
// tests/compatibility/out/ but nothing gated the threshold, so a regression
// would have shown up as the note quietly never appearing again.
static void test_kv_trade_note(void) {
    const uint64_t GB = 1000000000ull;

    // the case it exists for: 3.36 GB of KV, 7 of 32 layers displaced
    ck(model_kv_trade_note(25, 32, 3360 * (GB / 1000), 6 * GB),
       "a KV cache dominating the device earns the note");

    // a full offload traded nothing away
    ck(!model_kv_trade_note(32, 32, 3360 * (GB / 1000), 6 * GB),
       "a fully offloaded model gets no note");
    // and neither did a load that put nothing on the device
    ck(!model_kv_trade_note(0, 32, 3360 * (GB / 1000), 6 * GB),
       "a CPU-only load gets no note");

    // a split forced by the model's own size is not a trade -c can take back,
    // so a small KV against big weights must stay quiet
    ck(!model_kv_trade_note(25, 32, 1 * GB, 40 * GB),
       "a model simply too big for the card gets no note");

    // the threshold is strict: exactly a quarter is not "dominating"
    ck(!model_kv_trade_note(25, 32, 5 * GB, 20 * GB),
       "the note needs more than a quarter, not exactly a quarter");
    ck(model_kv_trade_note(25, 32, 5 * GB + 1, 20 * GB),
       "one byte past the threshold does earn it");

    // unknown sizes must not be reported as a trade
    ck(!model_kv_trade_note(25, 32, 0, 20 * GB),
       "an unmeasured KV size gets no note");
    ck(!model_kv_trade_note(25, 32, 5 * GB, 0),
       "an unmeasured weight size gets no note");
}

// Ring sizing is also admission arithmetic that real fixtures cannot safely
// reach at its upper boundary: -c/-b and GGUF windows accept INT_MAX, while an
// overflowing window + batch can turn negative before any allocation fails.
static void test_kv_ring_rows(void) {
    ck(model_kv_ring_rows(32, 64, 1024) == 96,
       "a useful ring is window plus one in-flight batch");
    ck(model_kv_ring_rows(900, 124, 1024) == 1024,
       "a ring that saves no rows stays flat");
    ck(model_kv_ring_rows(INT_MAX, INT_MAX, INT_MAX) == INT_MAX,
       "ring sizing saturates before signed addition can overflow");
}

// The device offload budget (model_gpu_budget): what the layer fit may
// spend on weights and KV. The 2026-09-14 Windows report: on a 12 GB card
// the fit filled VRAM to 11.7 GB from the driver's free-memory view and WDDM
// then paged the process over PCIe (GPU 100% busy, a 300-token request not
// finished in 15 minutes), and on the datacenter MIG slice the same fit left
// 0.02 GB of slack and the recurrent state buffers, allocated last, were
// refused by the device allocator. The budget now respects the OS video
// memory budget for the process where the OS publishes one (WDDM,
// IDXGIAdapter3::QueryVideoMemoryInfo) and keeps a headroom that scales
// with the budget instead of a flat 512 MiB.
static void test_gpu_budget(void) {
    const uint64_t G = 1ull << 30, M = 1ull << 20;
    uint64_t headroom = 0;
    // no OS budget (Linux, or a driver without the query): the driver's free
    // view, with the larger of 512 MiB and one sixteenth held back
    uint64_t b = model_gpu_budget(23 * G, 24 * G, false, 0, 0, 0, &headroom);
    ck(b == 23 * G && headroom == 23 * G / 32,
       "no OS budget: the driver's free view, headroom one thirty-second of it");
    b = model_gpu_budget(6 * G, 8 * G, false, 0, 0, 0, &headroom);
    ck(headroom == 512 * M, "a small budget keeps the 512 MiB floor");
    // the OS budget is the process's share and bounds the driver's view:
    // 12.2 GB free by the driver, but WDDM budgets this process 10.9 GB of
    // which 0.8 is already in use
    b = model_gpu_budget((uint64_t)(12.2 * G), (uint64_t)(12.2 * G), true,
                         (uint64_t)(10.9 * G), (uint64_t)(0.8 * G), 0, &headroom);
    ck(b == (uint64_t)(10.9 * G) - (uint64_t)(0.8 * G),
       "the OS budget minus what is already in use bounds the driver's view");
    // an OS budget already exhausted yields nothing to offload, never a wrap
    b = model_gpu_budget(4 * G, 8 * G, true, 2 * G, 3 * G, 0, &headroom);
    ck(b == 0, "an exhausted OS budget is zero, not a wrapped subtraction");
    // --reserve-vram caps the budget at that share of the card, after both
    b = model_gpu_budget(12 * G, 12 * G, true, 11 * G, 0, 85, &headroom);
    ck(b == 12 * G / 100 * 85, "--reserve-vram caps below the OS budget");
    b = model_gpu_budget(12 * G, 12 * G, true, 9 * G, 0, 85, &headroom);
    ck(b == 9 * G, "and the OS budget caps below --reserve-vram");
    // the headroom follows the budget the fit will actually use (a case
    // where a thirty-second clears the 512 MiB floor: 20 GB of OS budget on
    // a 24 GB card)
    b = model_gpu_budget(24 * G, 24 * G, true, 20 * G, 0, 0, &headroom);
    ck(b == 20 * G && headroom == 20 * G / 32, "headroom is taken from the effective budget");

    // R6.141: model_gpu_budget_plan — one pure budget function for every
    // placement and fit path, including inkling2_loop's already_held buffers
    model_gpu_budget_info bi;
    b = model_gpu_budget_plan(14 * G, 16 * G, false, 0, 0, 0, 256 * M, &bi);
    ck(b == 14 * G && bi.budget == 14 * G && !bi.os_known && !bi.os_bound && !bi.reserve_bound &&
       bi.driver_free == 14 * G && bi.driver_total == 16 * G && bi.reserve_cap == 0,
       "no OS budget, no reserve: already_held does not double-subtract from driver_free");

    // OS budget below driver free: os_bound is true and exact os_avail wins
    b = model_gpu_budget_plan(14 * G, 16 * G, true, 11 * G, 1 * G, 0, 256 * M, &bi);
    ck(b == 10 * G && bi.os_known && bi.os_bound && !bi.reserve_bound &&
       bi.os_budget == 11 * G && bi.os_usage == 1 * G && bi.os_avail == 10 * G,
       "OS budget below driver_free binds and reports os_avail = os_budget - os_usage");

    // OS budget above driver free: driver_free stays, os_bound is false
    b = model_gpu_budget_plan(10 * G, 16 * G, true, 14 * G, 1 * G, 0, 0, &bi);
    ck(b == 10 * G && bi.os_known && !bi.os_bound && !bi.reserve_bound && bi.os_avail == 13 * G,
       "OS budget above driver_free does not raise budget or claim os_bound");

    // Exhausted OS budget (usage >= budget): clamps to 0 without wrap and binds
    b = model_gpu_budget_plan(10 * G, 16 * G, true, 2 * G, 3 * G, 0, 0, &bi);
    ck(b == 0 && bi.os_known && bi.os_bound && bi.os_avail == 0 && bi.headroom == 512 * M,
       "exhausted OS budget clamps to 0 with os_bound=true");

    // --reserve vram=P deducts already_held (Inkling's reserved buffers)
    b = model_gpu_budget_plan(14 * G, 16 * G, false, 0, 0, 50, 512 * M, &bi);
    uint64_t cap50 = 16 * G / 100 * 50;
    ck(b == cap50 - 512 * M && bi.reserve_cap == cap50 && bi.reserve_bound && !bi.os_bound,
       "--reserve vram=P deducts already_held buffers cleanly");

    // already_held >= reserve_cap saturates at 0 without unsigned underflow
    b = model_gpu_budget_plan(14 * G, 16 * G, false, 0, 0, 1, 1 * G, &bi);
    ck(b == 0 && bi.reserve_bound && !bi.os_bound,
       "already_held past reserve_cap saturates at 0");

    // Interaction: OS budget tighter than --reserve -> os_bound wins
    b = model_gpu_budget_plan(14 * G, 16 * G, true, 7 * G, 1 * G, 50, 512 * M, &bi);
    ck(b == 6 * G && bi.os_bound && !bi.reserve_bound,
       "OS budget tighter than --reserve sets os_bound=true, reserve_bound=false");

    // Interaction: --reserve tighter than OS budget -> reserve_bound wins
    b = model_gpu_budget_plan(14 * G, 16 * G, true, 12 * G, 1 * G, 50, 512 * M, &bi);
    ck(b == cap50 - 512 * M && !bi.os_bound && bi.reserve_bound,
       "--reserve tighter than OS budget sets reserve_bound=true, os_bound=false");

    // RUNNER_TEST_GPU_OS_BUDGET seam parser: exact valid and invalid cases
    uint64_t sb = 99, su = 99;
    ck(model_parse_os_budget_seam("10737418240", &sb, &su) && sb == 10 * G && su == 0,
       "seam parser: single integer sets usage=0");
    ck(model_parse_os_budget_seam("10737418240,1073741824", &sb, &su) && sb == 10 * G && su == 1 * G,
       "seam parser: budget,usage pair");
    ck(model_parse_os_budget_seam("0,0", &sb, &su) && sb == 0 && su == 0,
       "seam parser: zero pair");
    ck(!model_parse_os_budget_seam(NULL, &sb, &su) && !model_parse_os_budget_seam("", &sb, &su) &&
       !model_parse_os_budget_seam("-1", &sb, &su) && !model_parse_os_budget_seam("100,", &sb, &su) &&
       !model_parse_os_budget_seam(",100", &sb, &su) && !model_parse_os_budget_seam("100,200,300", &sb, &su) &&
       !model_parse_os_budget_seam("100MB", &sb, &su) && !model_parse_os_budget_seam("999999999999999999999999", &sb, &su),
       "seam parser rejects empty, negative, trailing, extra fields, and overflow");
}


// R3.63: which cache format puts every layer on the card when the default
// one leaves some on the CPU. A split is slower even one layer short (the
// lab, Gemma 4 31B: 1.6x on prompt reading, 1.26x on generation), and six
// files of the support list miss full offload on an 8 or 12 GB card by less
// than the q8 cache saves. model_fit_full_offload() names the first format,
// in the report's order, that holds all layers; -1 when the default already
// does, when none does, or when the split was capped by --gpu-layers.
static void test_fit_full_offload(const char *fixture) {
    gguf_file g;
    if (!fixture || !gguf_open_header(&g, fixture)) {
        ck(0, "full offload: the test.gguf header opens");
        return;
    }
    // a long context, so the cache is what decides the split of a toy model
    model_fit base;
    ck(model_fit_report(&g, 65536, 0, false, NULL, GPU_AUTO, &base), "full offload: report from the header");
    int nl = base.n_layer;
    model_fit f = base;
    model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false);
    ck(f.gpu_layers[FIT_KV_F16] == nl && model_fit_full_offload(&f) == -1,
       "full offload: the default cache holds every layer, nothing to name");
    f = base;
    model_fit_gpu(&g, &f, 1, 0, 0, false);
    ck(model_fit_full_offload(&f) == -1, "full offload: no format holds every layer, nothing to name");

    // the case: a budget where f16 leaves a layer on the CPU and a smaller
    // format holds them all. It must exist for this fixture, or the checks
    // below say nothing.
    int found = 0;
    for (uint64_t b = 1 << 16; b < (1ull << 34) && !found; b += b / 64 + 1) {
        f = base;
        model_fit_gpu(&g, &f, b, 0, 0, false);
        if (f.gpu_layers[FIT_KV_F16] < 0 || f.gpu_layers[FIT_KV_F16] >= nl) continue;
        int want = -1;
        for (int k = 1; k < 4 && want < 0; k++)
            if (f.gpu_layers[k] == nl) want = k;
        if (want < 0) continue;
        found = 1;
        ck(model_fit_full_offload(&f) == want, "full offload: names the first format that holds every layer");
        // one byte per layer short of that format's need: it no longer holds them
        model_fit capped = base;
        model_fit_gpu(&g, &capped, b, 0, nl - 1, false);
        ck(capped.gpu_layers[want] == nl - 1 && model_fit_full_offload(&capped) == -1,
           "full offload: a split capped by --gpu-layers names nothing");
    }
    ck(found, "full offload: the case exists (f16 short, a smaller cache whole)");
    gguf_close(&g);
}

// --fit on a discrete GPU (model_fit_gpu): the split, and the verdict that
// compares RAM with what the split leaves on the host. The regression is the
// 1.0.0 clean-setup run on an RTX 3070: granite-4.2-8b Q4_K_M at 16k, served
// with 35 of 40 layers on the card, was told PAGES because the verdict
// added every weight and every KV row to the RAM bill.

// the text report's verdict words, from the shared decision (R10.32): the plan
// the fit takes, the device split when there is one
static const char *fit_verdict(const model_fit *f) {
    return model_fit_verdict_text(model_fit_decide(f, f->gpu));
}
static void test_fit_gpu(const char *fixture) {
    gguf_file g;
    if (!fixture || !gguf_open_header(&g, fixture)) {
        ck(0, "fit gpu: the test.gguf header opens");
        return;
    }
    model_fit base;
    ck(model_fit_report(&g, 512, 0, false, NULL, GPU_AUTO, &base), "fit gpu: report from the header");
    int nl = base.n_layer;

    // A budget far beyond the file: every layer and the output on the device,
    // so the host keeps nothing but what was never a layer.
    model_fit f = base;
    ck(model_fit_gpu(&g, &f, 1ull << 40, 512ull << 20, 0, false), "fit gpu: fills");
    ck(f.gpu && f.gpu_layers[FIT_KV_F16] == nl, "fit gpu: huge budget, all layers");
    ck(f.host_need[FIT_KV_F16] < base.weights, "fit gpu: host keeps less than the file");

    // A budget below the fixed charge: nothing offloads, and the host bill is
    // exactly the RAM-only one, so the verdicts cannot disagree.
    f = base;
    model_fit_gpu(&g, &f, 1, 512ull << 20, 0, false);
    ck(f.gpu_layers[FIT_KV_F16] == 0, "fit gpu: tiny budget, no layers");
    ck(f.host_need[FIT_KV_F16] == base.weights + base.kv_f16,
       "fit gpu: tiny budget bills the whole file and cache to RAM");
    f.available = base.weights + base.kv_f16;
    model_fit r = base; r.available = f.available;
    ck(!strcmp(fit_verdict(&f), fit_verdict(&r)),
       "fit gpu: no offload, same verdict as RAM-only");

    // --gpu-layers caps the split like the loader's override.
    f = base;
    model_fit_gpu(&g, &f, 1ull << 40, 512ull << 20, 1, false);
    ck(f.gpu_layers[FIT_KV_F16] == 1, "fit gpu: max_layers caps the split");

    // The bug: RAM too small for file + cache, enough for what stays on the
    // host. RAM-only says PAGES; the GPU-aware verdict must say FITS.
    f = base;
    model_fit_gpu(&g, &f, 1ull << 40, 512ull << 20, 0, false);
    f.available = f.host_need[FIT_KV_F16];
    r = base; r.available = f.available;
    ck(f.available < base.hot + base.kv_fp4, "fit gpu: the case is real (RAM-only short)");
    ck(!strcmp(fit_verdict(&r), "PAGES"), "fit gpu: RAM-only verdict pages");
    ck(!strcmp(fit_verdict(&f), "FITS"), "fit gpu: offloaded verdict fits");
    // and one byte less RAM than the host needs is not a fit at f16
    f.available = f.host_need[FIT_KV_F16] - 1;
    ck(strcmp(fit_verdict(&f), "FITS") != 0, "fit gpu: one byte short is not FITS");

    // The device bytes never exceed the budget, for any format and budget.
    for (uint64_t b = 1; b < (64ull << 20); b = b * 3 + 7) {
        f = base;
        model_fit_gpu(&g, &f, b, 0, 0, false);
        for (int k = 0; k < 4; k++)
            if (f.gpu_layers[k] >= 0 && f.gpu_used[k] > b) {
                ck(0, "fit gpu: device bytes stay inside the budget");
                b = UINT64_MAX / 4;
                break;
            }
    }
    ck(1, "fit gpu: budget sweep done");

    // The host keeps the whole KV cache, offloaded layers included: a CUDA
    // load's host copy is the authoritative one (cuda.c kv_copyback), so a
    // full split still bills every KV row to RAM.
    // Both formats take every layer, so the weights left behind are the same
    // and the two host bills differ by the two whole caches (the rule this
    // replaced billed only the CPU layers' rows: zero here, for both). The
    // fixture's heads are 16 wide, so its quantized format is fp4: a q8 row
    // would cut a head mid-block, and the load keeps f16 (R6.68.40; this
    // compared q8 until the fit stopped offering it).
    f = base;
    model_fit_gpu(&g, &f, 1ull << 40, 512ull << 20, 0, false);
    ck(base.kv_fp4 && f.gpu_layers[FIT_KV_F16] == nl && f.gpu_layers[FIT_KV_FP4] == nl,
       "fit gpu: the fixture takes a full split in f16 and fp4");
    ck(f.host_need[FIT_KV_F16] - f.host_need[FIT_KV_FP4] == base.kv_f16 - base.kv_fp4,
       "fit gpu: a full split still bills the whole KV cache to RAM");
    ck(!base.kv_q8 && f.gpu_layers[FIT_KV_Q8] == -1,
       "fit gpu: 16-wide heads take no q8 cache, as the load takes none");

    // --parallel N: each slot pays its own KV (host and device) and device
    // scratch, the weights once; the split and both verdicts charge N.
    model_fit one = base, two = base;
    two.n_seq = 2;
    model_fit_gpu(&g, &one, 1ull << 40, 512ull << 20, 0, false);
    model_fit_gpu(&g, &two, 1ull << 40, 512ull << 20, 0, false);
    ck(two.gpu_fixed > one.gpu_fixed, "fit slots: a second slot adds its scratch to the fixed charge");
    ck(two.host_need[FIT_KV_F16] == one.host_need[FIT_KV_F16] + base.kv_f16,
       "fit slots: a second slot adds exactly one more KV cache to RAM");
    model_fit r1 = base, r2 = base;
    r2.n_seq = 2;
    r1.available = r2.available = base.hot + base.kv_f16;
    ck(!strcmp(fit_verdict(&r1), "FITS"), "fit slots: one slot fits at f16");
    ck(strcmp(fit_verdict(&r2), "FITS") != 0, "fit slots: two slots at f16 do not");

    // A row-gathered table never uploads. Removing 1024 such bytes from the
    // host estimate must save exactly 1024 bytes at every split, not a share
    // proportional to the device weights. The CLI header fixture tests the
    // E-series classification; this checks the discrete-GPU accounting seam.
    for (int cap = 0; cap <= 1; cap++) {
        uint64_t budget = cap ? 1 : 1ull << 40;
        model_fit flat = base, gathered = base;
        gathered.gathered = 1024;
        gathered.hot -= 1024;
        model_fit_gpu(&g, &flat, budget, 512ull << 20, 0, false);
        model_fit_gpu(&g, &gathered, budget, 512ull << 20, 0, false);
        ck(flat.host_need[FIT_KV_F16] - gathered.host_need[FIT_KV_F16] == 1024,
           "fit gpu: gathered bytes leave the host bill at full and zero offload");
        ck(flat.gpu_used[FIT_KV_F16] == gathered.gpu_used[FIT_KV_F16],
           "fit gpu: a host-only gathered table changes no device allocation");
    }
    gguf_close(&g);
}

// The split's boundaries, to the byte. The fit is the loader's leading-layer
// placement read off the header: a fixed charge (scratch and headroom; the
// token embedding is staged from the host), then whole layers, each its
// weights plus its KV, while they fit; a split that took every layer also
// owes the output projection, once (a tied head is the embedding table),
// else the last layer goes back. These cases rebuild each figure from the header the way the fit does
// and check the decision one byte either side of every boundary, so a change
// to the placement arithmetic (the CUDA and Metal loaders keep their own
// copies of it) shows up as a moved boundary, not a vague "fits".
static void test_fit_gpu_boundaries(const char *fixture) {
    gguf_file g;
    if (!fixture || !gguf_open_header(&g, fixture)) {
        ck(0, "fit gpu boundaries: the test.gguf header opens");
        return;
    }
    model_fit base;
    ck(model_fit_report(&g, 512, 0, false, NULL, GPU_AUTO, &base), "fit gpu boundaries: report");
    int nl = base.n_layer;
    uint64_t lb[64] = {0}, tok = 0, out = 0;
    ck(nl > 1 && nl <= 64, "fit gpu boundaries: a multi-layer fixture");
    if (nl <= 1 || nl > 64) { gguf_close(&g); return; }
    for (uint64_t i = 0; i < g.n_tensors; i++) {
        const gguf_tensor *t = &g.tensors[i];
        int l = -1, n = 0;
        if (sscanf(t->name, "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < nl)
            lb[l] += t->nbytes;
        else if (!strcmp(t->name, "token_embd.weight")) tok = t->nbytes;
        else if (!strcmp(t->name, "output.weight")) out = t->nbytes;
    }
    if (!out) out = tok;
    const uint64_t extra = out;
    model_fit f = base;
    model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false);
    const uint64_t fixed = f.gpu_fixed;
    // R3.82.6 PR-B: per-layer device cost includes KV, KV gather, and any
    // 2 MiB granule rounding step from the table; read the exact fitted layer
    // deltas at G=1 and G=nl-1 and verify every 1-byte boundary around them.
    const int K = FIT_KV_F16;
    const uint64_t all_full = f.gpu_used[K];
    const uint64_t all = all_full - extra;
    f = base; model_fit_gpu(&g, &f, 1ull << 40, 0, 1, false);
    const uint64_t c_one = f.gpu_used[K] - fixed;
    f = base; model_fit_gpu(&g, &f, 1ull << 40, 0, nl - 1, false);
    const uint64_t u_prev = f.gpu_used[K];

    f = base; model_fit_gpu(&g, &f, fixed - 1, 0, 0, false);
    ck(f.gpu_layers[K] == 0 && f.gpu_used[K] == 0,
       "fit gpu boundaries: below the fixed charge nothing is on the device");
    f = base; model_fit_gpu(&g, &f, fixed, 0, 0, false);
    ck(f.gpu_layers[K] == 0 && f.gpu_used[K] == fixed,
       "fit gpu boundaries: the fixed charge alone holds no layer");
    f = base; model_fit_gpu(&g, &f, fixed + c_one - 1, 0, 0, false);
    ck(f.gpu_layers[K] == 0, "fit gpu boundaries: a byte short of the first layer");
    f = base; model_fit_gpu(&g, &f, fixed + c_one, 0, 0, false);
    ck(f.gpu_layers[K] == 1 && f.gpu_used[K] == fixed + c_one,
       "fit gpu boundaries: exactly the first layer");
    // every layer fits but the full split's charge does not: the last layer
    // goes back to the host
    f = base; model_fit_gpu(&g, &f, all, 0, 0, false);
    ck(f.gpu_layers[K] == nl - 1 && f.gpu_used[K] == u_prev,
       "fit gpu boundaries: all layers without the output charge give one back");
    f = base; model_fit_gpu(&g, &f, all + extra - 1, 0, 0, false);
    ck(f.gpu_layers[K] == nl - 1,
       "fit gpu boundaries: a byte short of the full split (output charged once)");
    f = base; model_fit_gpu(&g, &f, all + extra, 0, 0, false);
    ck(f.gpu_layers[K] == nl && f.gpu_used[K] == all + extra,
       "fit gpu boundaries: exactly the full split, output included");
    // --gpu-layers below the natural split caps it; at or above, changes nothing
    f = base; model_fit_gpu(&g, &f, all + extra, 0, nl - 1, false);
    ck(f.gpu_layers[K] == nl - 1, "fit gpu boundaries: max_layers caps a full split");
    f = base; model_fit_gpu(&g, &f, fixed + c_one, 0, nl, false);
    ck(f.gpu_layers[K] == 1, "fit gpu boundaries: a cap above the split changes nothing");
    // the headroom is part of the fixed charge, byte for byte
    f = base; model_fit_gpu(&g, &f, 1ull << 40, 4096, 0, false);
    ck(f.gpu_fixed == fixed + 4096, "fit gpu boundaries: headroom joins the fixed charge");
    // two slots: fixed charge includes 2x instance charge + gate batch once,
    // and the first layer costs weights + 2x per-instance KV/gather delta
    model_fit two = base; two.n_seq = 2;
    model_fit_gpu(&g, &two, 1ull << 40, 0, 1, false);
    const uint64_t fixed2 = two.gpu_fixed;
    const uint64_t c_one2 = two.gpu_used[K] - fixed2;
    ck(two.gpu_batch_charge > 0 && fixed2 > fixed,
       "fit gpu boundaries: two slots charge gate batch once plus second instance");
    two = base; two.n_seq = 2; model_fit_gpu(&g, &two, fixed2 + c_one2 - 1, 0, 0, false);
    ck(two.gpu_layers[K] == 0, "fit gpu boundaries: two slots, a byte short of the first layer");
    two = base; two.n_seq = 2; model_fit_gpu(&g, &two, fixed2 + c_one2, 0, 0, false);
    ck(two.gpu_layers[K] == 1 && two.gpu_used[K] == fixed2 + c_one2,
       "fit gpu boundaries: two slots, exactly the first layer");
    gguf_close(&g);
}

// The split's decisions as the backends now share them (gpu_plan_*), on
// numbers worked by hand: every boundary one unit either side.
static void test_gpu_plan(void) {
    const uint64_t cost[4] = { 10, 20, 30, 40 };
    uint64_t used = 5;
    ck(gpu_plan_prefix(cost, 4, 0, 35, &used) == 2 && used == 35,
       "plan prefix: exactly two layers (5 + 10 + 20 = 35)");
    used = 5;
    ck(gpu_plan_prefix(cost, 4, 0, 34, &used) == 1 && used == 15,
       "plan prefix: one unit short of the second layer");
    used = 5;
    ck(gpu_plan_prefix(cost, 4, 0, 105, &used) == 4 && used == 105,
       "plan prefix: every layer, exactly");
    used = 5;
    ck(gpu_plan_prefix(cost, 4, 2, 1000, &used) == 2 && used == 35,
       "plan prefix: the cap stops a split that would fit");
    used = 5;
    ck(gpu_plan_prefix(cost, 4, 9, 1000, &used) == 4,
       "plan prefix: a cap above the layer count changes nothing");
    used = 5;
    ck(gpu_plan_prefix(cost, 4, 0, 14, &used) == 0 && used == 5,
       "plan prefix: the first layer short leaves the fixed charge alone");
    used = 0;
    ck(gpu_plan_prefix(cost, 4, 0, 0, &used) == 0, "plan prefix: a zero budget takes nothing");
    used = 6;
    ck(gpu_plan_prefix(cost, 4, 0, 5, &used) == 0 && used == 6,
       "plan prefix: a fixed charge over the budget takes nothing");
    const uint64_t first_small[3] = { 10, 50, 1 };
    used = 0;
    ck(gpu_plan_prefix(first_small, 3, 0, 20, &used) == 1,
       "plan prefix: the first layer that does not fit ends the run");
    const uint64_t huge[2] = { UINT64_MAX - 10, 100 };
    used = 20;
    ck(gpu_plan_prefix(huge, 2, 0, UINT64_MAX, &used) == 0 && used == 20,
       "plan prefix: a sum past 64 bits refuses rather than wraps");
    used = 0;
    ck(gpu_plan_prefix(huge, 2, 0, UINT64_MAX, &used) == 1 && used == UINT64_MAX - 10,
       "plan prefix: up to the last representable byte");

    bool back = true;
    int G = 4;
    const uint64_t lc[4] = { 20, 20, 20, 25 };   // the layers' costs (weights + KV)
    uint64_t u = 90;
    ck(gpu_plan_full_split(&G, 4, &u, lc, 10, 100, &back) && G == 4 && !back && u == 90,
       "plan full: the tail fits exactly");
    G = 4; u = 90;
    ck(!gpu_plan_full_split(&G, 4, &u, lc, 11, 100, &back) && G == 3 && back,
       "plan full: one unit short hands the last layer back");
    // R6.68.64: the handed-back layer's cost leaves `used`. The CUDA loader
    // kept it, so its plan (and the prompt window sized from it) counted a
    // host layer on the device, while the fit subtracted it.
    ck(u == 65, "plan full: the layer handed back leaves the plan's bytes");
    G = 3; u = 10;
    ck(!gpu_plan_full_split(&G, 4, &u, lc, 1, 100, &back) && G == 3 && !back && u == 10,
       "plan full: a partial split is left as it is");
    G = 1; u = 99;
    ck(!gpu_plan_full_split(&G, 1, &u, lc, 2, 100, &back) && G == 1 && !back && u == 99,
       "plan full: a one-layer model keeps its layer");
    G = 2; u = 101;
    ck(!gpu_plan_full_split(&G, 2, &u, lc, 0, 100, &back) && G == 1 && back && u == 81,
       "plan full: an over-budget total is not full, never a wrapped subtraction");

    // banks: layers 0 and 2 dense, 1, 3 and 4 routed
    const bool moe[5] = { false, true, false, true, true };
    const uint64_t bank[5] = { 0, 30, 0, 30, 30 };
    bool host[5] = { false, true, false, true, true };
    used = 10;
    int placed = gpu_plan_expert_banks(moe, bank, 5, 5, 75, &used, host, 0, 0);
    ck(placed == 2 && used == 70 && !host[1] && !host[3] && host[4],
       "plan banks: shallowest first while each fits with the reserve held back");
    bool host2[5] = { false, true, false, true, true };
    used = 10;
    ck(gpu_plan_expert_banks(moe, bank, 5, 6, 75, &used, host2, 0, 0) == 1 &&
       used == 40 && !host2[1] && host2[3],
       "plan banks: one unit of reserve more and the second bank stays home");
    bool host3[5] = { false, true, false, true, true };
    used = 10;
    ck(gpu_plan_expert_banks(moe, bank, 3, 0, 1000, &used, host3, 0, 0) == 1 &&
       host3[3] && host3[4],
       "plan banks: only the device layers' banks are candidates");
    bool host4[5] = { false, true, false, true, true };
    used = 10;
    placed = gpu_plan_expert_banks(moe, bank, 5, 0, 1000, &used, host4, 1, 3);
    ck(placed == 2 && used == 70 && !host4[1] && !host4[3] && host4[4],
       "plan banks: a retry hands back the deepest bank of the first attempt's three");
    bool host5[5] = { false, true, false, true, true };
    used = 10;
    placed = gpu_plan_expert_banks(moe, bank, 5, 0, 1000, &used, host5, 4, 3);
    ck(placed == 0 && used == 10 && host5[1] && host5[3] && host5[4],
       "plan banks: a trim past the first attempt's count hands back every bank");

    // the device's own rules: allocation rounding of a bound tensor, and the
    // RAM cap of an integrated device
    const uint64_t MiB = 1ull << 20;
    ck(gpu_plan_binding_bytes(0, true) == 0, "plan binding: an empty tensor costs nothing");
    ck(gpu_plan_binding_bytes(1, true) == 2 * MiB, "plan binding: one byte bound is one granule");
    ck(gpu_plan_binding_bytes(2 * MiB, true) == 2 * MiB, "plan binding: a whole granule stays one");
    ck(gpu_plan_binding_bytes(2 * MiB + 1, true) == 4 * MiB, "plan binding: one byte over is two");
    ck(gpu_plan_binding_bytes(2 * MiB + 1, false) == 2 * MiB + 1,
       "plan binding: inside one upload a tensor costs its own bytes");
    ck(gpu_plan_unified_cap(24ull << 30, 0) == 24ull << 30,
       "plan unified: an unknown RAM figure leaves the budget");
    ck(gpu_plan_unified_cap(24ull << 30, 10ull << 30) == 10ull << 30,
       "plan unified: available RAM below the driver's view caps it");
    ck(gpu_plan_unified_cap(8ull << 30, 10ull << 30) == 8ull << 30,
       "plan unified: more RAM than the driver's view changes nothing");

    // the device tensors' stretches: a gap up to the granularity joins
    // the stretch around it, one byte more starts a new one; overlapping or
    // touching tensors are one stretch; the count without the arrays
    {
        const uint64_t off[5] = { 100, 200, 300 + GPU_PLAN_GRAN, 400 + 2 * GPU_PLAN_GRAN + 1, 450 + 2 * GPU_PLAN_GRAN };
        const uint64_t len[5] = { 100, 100, 100, 50, 10 };
        uint64_t lo[5], hi[5];
        int k = gpu_plan_runs(off, len, 5, GPU_PLAN_GRAN, lo, hi);
        ck(k == 2 && lo[0] == 100 && hi[0] == 400 + GPU_PLAN_GRAN,
           "plan runs: touching tensors and a gap of exactly the granularity join");
        ck(k == 2 && lo[1] == 400 + 2 * GPU_PLAN_GRAN + 1 && hi[1] == 460 + 2 * GPU_PLAN_GRAN,
           "plan runs: one byte past the granularity starts a stretch, a later tensor joins it");
        ck(gpu_plan_runs(off, len, 5, GPU_PLAN_GRAN, NULL, NULL) == 2,
           "plan runs: counting without the arrays");
        ck(gpu_plan_runs(off, len, 0, GPU_PLAN_GRAN, NULL, NULL) == 0,
           "plan runs: no tensors, no stretch");
        const uint64_t ov[2] = { 0, 50 }, ol[2] = { 100, 10 };
        ck(gpu_plan_runs(ov, ol, 2, 0, lo, hi) == 1 && hi[0] == 100,
           "plan runs: a tensor inside another adds nothing");
    }
}

// The CUDA prompt window (C1 step 2): the scratch charge is the loader's
// own, split per column, and a wider window spends only what the split left
// spare. Anchor: the per-column and fixed bytes below are hand computed from
// Qwen2.5-7B's widths (n_embd = q_dim = 3584, kv_dim 512, n_ff 18944, 28
// heads, vocab 152064) at a 4096 context, and at 64 columns they must equal
// the formula the plan used before the window existed.
static void test_gpu_window(void) {
    gpu_act_cost c = model_gpu_act_cost(3584, 3584, 3584, 512, 18944, 28, 4096, 152064);
    ck(c.per_col == 227328ull, "window: per-column scratch, hand computed (4 * 56832)");
    ck(c.fixed == 29968384ull, "window: fixed scratch, hand computed (4 * (64*28*4096 + 152064))");
    ck(c.fixed + 64 * c.per_col == 4ull * (64ull * (3584 + 3 * 3584 + 3584 + 2 * 512 +
                                                    2 * 18944 + 28ull * 4096) + 152064),
       "window: at 64 columns the charge is the pre-window formula");
    uint64_t pc = c.per_col;
    ck(model_gpu_window((512 - 64) * pc, pc, 1, 512, 0) == 512,
       "window: spare exactly covering 512 columns gives 512");
    ck(model_gpu_window((512 - 64) * pc - 1, pc, 1, 512, 0) == 448,
       "window: one byte short gives the next multiple of 64 down");
    ck(model_gpu_window((512 - 64) * pc, pc, 2, 512, 0) == 256,
       "window: two slots each pay their own columns");
    ck(model_gpu_window(0, pc, 1, 512, 0) == 64, "window: no spare budget stays at 64");
    ck(model_gpu_window(UINT64_MAX / 2, pc, 1, 100, 0) == 64,
       "window: -b 100 caps it below the next multiple of 64 above 64");
    ck(model_gpu_window(UINT64_MAX / 2, pc, 1, 200, 0) == 192, "window: -b 200 gives 192");
    ck(model_gpu_window(UINT64_MAX / 2, pc, 1, 32, 0) == 64,
       "window: a batch below 64 still allocates the minimum");
    ck(model_gpu_window(UINT64_MAX / 2, pc, 1, 4096, 0) == 512, "window: never wider than 512");
    ck(model_gpu_window(UINT64_MAX / 2, pc, 1, 512, 128) == 128,
       "window: RUNNER_CUDA_WINDOW narrows it");
    ck(model_gpu_window(0, pc, 1, 512, 512) == 64,
       "window: a forced width never spends budget the split did not leave");

    // Per-forward tile selector invariants and pinned multi-tile splits:
    ck(model_gpu_tile_step(384, 384, true) == 384, "tile_step: single-tile 384 stays 384");
    ck(model_gpu_tile_step(384, 385, true) == 384, "tile_step: 385 at win 384 avoids 129-col wide pad");
    ck(model_gpu_tile_step(384, 448, true) == 384, "tile_step: 448 at win 384 keeps 384 + 64");
    ck(model_gpu_tile_step(384, 449, true) == 256, "tile_step: 449 at win 384 balances 256 + 193");
    ck(model_gpu_tile_step(384, 480, true) == 256, "tile_step: 480 at win 384 balances 256 + 224");
    ck(model_gpu_tile_step(384, 512, true) == 256, "tile_step: 512 at win 384 balances 256 + 256");
    ck(model_gpu_tile_step(384, 512, false) == 384, "tile_step: wide_tc off keeps greedy 384");
    ck(model_gpu_tile_step(448, 448, true) == 448, "tile_step: single-tile 448 stays 448");
    ck(model_gpu_tile_step(448, 449, true) == 256, "tile_step: 449 at win 448 drops 1-col tail via 256 + 193");
    ck(model_gpu_tile_step(448, 512, true) == 256, "tile_step: 512 at win 448 saves 64 padded cols via 256 + 256");
    ck(model_gpu_tile_step(448, 640, true) == 384, "tile_step: 640 at win 448 saves 128 padded cols via 384 + 256");
    ck(model_gpu_tile_step(448, 768, true) == 384, "tile_step: 768 at win 448 saves 128 padded cols via 384 + 384");
    ck(model_gpu_tile_step(448, 1024, true) == 384, "tile_step: 1024 at win 448 steps 384 + 384 + 256");
    {
        long bad_k = 0, bad_bounds = 0, bad_cols = 0;
        for (int win = 64; win <= 768; win += 16) {
            for (int n_tot = 1; n_tot <= 2048; n_tot++) {
                int gk = (n_tot + win - 1) / win;
                int qg = n_tot / win, rg = n_tot % win;
                int g_pad = win <= 1 ? win : win <= 64 ? 64 : ((win + 127) / 128) * 128;
                int r_pad = rg <= 1 ? rg : rg <= 64 ? 64 : ((rg + 127) / 128) * 128;
                int g_cols = qg * g_pad + r_pad;
                int rem = n_tot, ck_tiles = 0, c_cols = 0;
                while (rem > 0) {
                    int tn = model_gpu_tile_step(win, rem, true);
                    if (tn < 1 || tn > win || tn > rem) { bad_bounds++; break; }
                    int t_pad = tn <= 1 ? tn : tn <= 64 ? 64 : ((tn + 127) / 128) * 128;
                    c_cols += t_pad;
                    rem -= tn;
                    ck_tiles++;
                }
                if (ck_tiles != gk) bad_k++;
                if (c_cols > g_cols) bad_cols++;
            }
        }
        ck(bad_k == 0 && bad_bounds == 0 && bad_cols == 0,
           "tile_step: strictly dominates greedy across all win=64..768 x n=1..2048");
    }
}

// R3.53: a header-only fixture, never a model load or GPU call. Two F16
// Q-bias vectors augment the plain fixture. Each of its four 64-element
// norms and two 64-element biases needs an independent 4-byte f32 table:
// 6 * 64 * 4 = 1536 bytes, in addition to their file representations.
static void test_fit_layer_tables(const char *fixture) {
    gguf_file g;
    if (!fixture || !gguf_open_header(&g, fixture)) { ck(0, "table fixture opens"); return; }
    ck(gguf_get_u32(&g, "llama.embedding_length", 0) == 64 &&
       gguf_get_u32(&g, "llama.block_count", 0) == 2, "table fixture has the known geometry");
    gguf_tensor *ts = realloc(g.tensors, (size_t)(g.n_tensors + 2) * sizeof(*ts));
    if (!ts) { gguf_close(&g); ck(0, "table fixture allocation"); return; }
    g.tensors = ts;
    for (int l = 0; l < 2; l++) {
        gguf_tensor *t = &g.tensors[g.n_tensors++];
        memset(t, 0, sizeof *t);
        snprintf(t->name, sizeof t->name, "blk.%d.attn_q.bias", l);
        // as the parser writes a 1-D tensor: its other dimensions count 1
        // (gguf.c refuses a 0 there). Written as 0 the tensor holds no
        // elements, and since R6.68.45 the fit's plan refuses it as a load
        // does.
        t->type = 1; t->n_dims = 1; t->ne[0] = 64; t->ne[1] = t->ne[2] = t->ne[3] = 1;
        t->nbytes = 128;
        g.data_bytes += 128;
    }
    uint64_t raw = 0;
    for (uint64_t i = 0; i < g.n_tensors; i++)
        if (!strncmp(g.tensors[i].name, "blk.", 4)) raw += g.tensors[i].nbytes;
    const gguf_tensor *out = gguf_find_tensor(&g, "output.weight");
    if (!out) out = gguf_find_tensor(&g, "token_embd.weight");
    model_fit f;
    ck(out && model_fit_report(&g, 512, 0, false, NULL, GPU_AUTO, &f), "table fixture report");
    if (!out) { gguf_close(&g); return; }
    model_fit f_full = f;
    ck(model_fit_gpu(&g, &f_full, 1ull << 40, 0, 0, false), "table fixture full fit");
    uint64_t fixed_tables = f_full.gpu_fixed;
    uint64_t inst0 = fixed_tables - 1536;
    uint64_t budget = f_full.gpu_used[FIT_KV_F16] - 1;
    ck(model_fit_gpu(&g, &f, budget, 0, 0, false), "table fixture device fit");
    ck(f.gpu_layers[FIT_KV_F16] == 1,
       "norm and bias f32 tables move the full split by one byte");
    ck(f.gpu_fixed == inst0 + 1536, "tables are shared fixed bytes, including host layers");
    gpu_layer_charge charge = model_cuda_layer_charge(&g, 0, false);
    ck(charge.file == raw / 2 && charge.tables == 768,
       "shared layer charge keeps file bytes and expanded tables distinct");
    f.n_seq = 2;
    ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false) &&
       f.gpu_fixed == 2 * inst0 + f.gpu_batch_charge + 1536,
       "two slots share the f32 tables, not two copies");
    gguf_close(&g);
}

// R6.68.78: nemotron_h_moe's host-experts default is one rule for a load
// (model_default_placement) and --info fit (its plan), over a table of
// routers. The fit restated it from the header and missed the group limit:
// softmax gating, scale 1 and two groups kept the experts home on a load
// while the fit planned them on the device.
static void moe_host_default_table(void) {
    static model_t m;
    static layer_t ly[2];
    #define NH_BASE() do { memset(&m, 0, sizeof m); memset(ly, 0, sizeof ly); \
        m.nemotron_h = true; m.n_expert = 4; m.n_ff_exp = 16; m.n_layer = 2;    \
        m.layers = ly; m.expert_gating = EXPERT_GATE_SIGMOID;                  \
        m.n_expert_groups = 1; m.expert_w_scale = 1.0f;                        \
        ly[0].is_moe = ly[1].is_moe = true; ly[0].n_ff_exp = ly[1].n_ff_exp = 16; } while (0)
    NH_BASE();
    ck(model_moe_router_host_default(&m), "moe host default: a sigmoid router stays home");
    NH_BASE(); m.expert_gating = EXPERT_GATE_SOFTMAX;
    ck(!model_moe_router_host_default(&m), "moe host default: a plain softmax router runs on the device");
    NH_BASE(); m.expert_gating = EXPERT_GATE_SOFTMAX; m.n_expert_groups = 2;
    ck(model_moe_router_host_default(&m),
       "moe host default: a group limit stays home (the case the fit's copy missed)");
    NH_BASE(); m.expert_gating = EXPERT_GATE_SOFTMAX; m.expert_w_scale = 2.5f;
    ck(model_moe_router_host_default(&m), "moe host default: a weight scale stays home");
    NH_BASE(); m.expert_gating = EXPERT_GATE_SOFTMAX; m.expert_w_scale = 0.0f;
    ck(!model_moe_router_host_default(&m), "moe host default: scale 0 is the plain router");
    NH_BASE(); m.moe_latent = 64;
    ck(!model_moe_router_host_default(&m), "moe host default: LatentMoE takes no placement");
    NH_BASE(); m.n_ff_exp = 24; ly[1].n_ff_exp = 24;
    ck(!model_moe_router_host_default(&m), "moe host default: varying widths take no placement");
    NH_BASE(); m.nemotron_h = false;
    ck(!model_moe_router_host_default(&m), "moe host default: only nemotron_h_moe");
    NH_BASE(); m.n_expert = 0;
    ck(!model_moe_router_host_default(&m), "moe host default: no experts, no placement");
    NH_BASE();
    plat_setenv("RUNNER_CPU_MOE_DEFAULT", "0");
    ck(!model_moe_router_host_default(&m), "moe host default: RUNNER_CPU_MOE_DEFAULT=0 turns it off");
    plat_setenv("RUNNER_CPU_MOE_DEFAULT", "1");
    ck(model_moe_router_host_default(&m), "moe host default: any other value leaves it on");
    #undef NH_BASE
}

// gpu_tables.h's rows (R6.68.29): the uploader and the fit index them by
// their id, so a row is at its own id's place, named, and present: a row
// left out of the designated list would be all zeros, id GT_ATTN_NORM, no
// labels. And every mixer row names a tensor.
static void gpu_tables_rows_are_whole(void) {
    const gpu_table_desc *rows = gpu_table_rows();
    int bad = 0;
    for (int t = 0; t < GT_COUNT; t++)
        if ((int)rows[t].id != t || !rows[t].table_label ||
            (rows[t].need != GT_NEED_NONE && !rows[t].upload_label)) bad++;
    ck(bad == 0, "gpu tables: every row sits at its id, with its labels");
    const gpu_mixer_desc *mix = gpu_mixer_rows();
    int unnamed = 0;
    for (int i = 0; i < GT_N_MIXER; i++) unnamed += !mix[i].names[0];
    ck(unnamed == 0, "gpu tables: every mixer row names its tensor");
}

// R22.11: the checked Qwen4 geometry (qwen4_checked_geometry): the checked model's
// structure matches its row, and a change to any one structural field does not, so
// the fit's gate and the load's guard hold every other geometry to the switch
static void test_qwen4_checked_geometry(void) {
    model_t *m = calloc(1, sizeof *m);
    ck(m != NULL, "qwen4 geometry: alloc");
    if (!m) return;
    m->qwen4_text_export = true; m->qsa = true;
    m->n_layer = 40; m->full_attn_interval = 4;
    m->n_embd = 2048; m->n_head = 16; m->n_head_kv = 2; m->head_dim = 256;
    m->n_expert = 256; m->n_expert_used = 8; m->n_ff_exp = 512; m->n_ff_shexp = 512;
    m->qwen4_index_heads = 4; m->qwen4_index_dim = 128; m->qsa_ratio = 4; m->qsa_budget = 2048;
    m->hc_count = 4; m->hc_low_rank = 256;
    m->ssm.conv_kernel = 4; m->ssm.inner = 4096; m->ssm.state = 128; m->ssm.v_heads = 32; m->ssm.groups = 16;
    m->n_vocab = 248320;
    const char *name = qwen4_checked_geometry(m);
    ck(name && strcmp(name, "Qwen4-35B-A3B") == 0, "qwen4 geometry: the checked model matches its row");
    int *fields[] = { &m->n_layer, &m->full_attn_interval, &m->n_embd, &m->n_head, &m->n_head_kv,
                      &m->head_dim, &m->n_expert, &m->n_expert_used, &m->n_ff_exp, &m->n_ff_shexp,
                      &m->qwen4_index_heads, &m->qwen4_index_dim, &m->qsa_ratio, &m->qsa_budget,
                      &m->hc_count, &m->hc_low_rank, &m->ssm.conv_kernel, &m->ssm.inner, &m->ssm.state,
                      &m->ssm.v_heads, &m->ssm.groups, &m->n_vocab };
    int moved = 0;
    for (size_t i = 0; i < sizeof fields / sizeof fields[0]; i++) {
        int keep = *fields[i];
        *fields[i] = keep + 1;
        if (qwen4_checked_geometry(m) == NULL) moved++;
        *fields[i] = keep;
    }
    ck(moved == (int)(sizeof fields / sizeof fields[0]), "qwen4 geometry: any one field changed is not a checked geometry");
    m->qsa = false;
    ck(qwen4_checked_geometry(m) == NULL, "qwen4 geometry: no sparse attention, no match");
    m->qsa = true; m->qwen4_text_export = false;
    ck(qwen4_checked_geometry(m) == NULL, "qwen4 geometry: not a Qwen4 text export, no match");
    free(m);
}

// R3.82.6: the buffers one CUDA instance allocates (model_gpu_inst_rows), the
// one list cuda.c allocates from. Pinned on a measured instance: every
// cuMemAlloc the allocator made for a second slot of gemma-4-26B-A4B-it Q4_0
// (29 of 30 layers on the device, -c 512, -b 64, window 64) on an RTX 5060 Ti
// before the table existed, in order: 36 allocations, 176,044,516 bytes. The
// widths are the file's (q_dim 8192 = 16 heads of the global layers' 512;
// kv_dim 2048; n_ff 2112; 128 experts, 8 a token, 704 wide); the device's
// decisions are that run's (KV gather on over 29 layers, TC2 on, twin on,
// moe-limb declined, no switch set).
static model_gpu_inst_shape gemma4_26b_shape(void) {
    model_gpu_inst_shape S;
    memset(&S, 0, sizeof S);
    S.mvb = 64; S.att_cols = 64; S.tc_n = 64; S.attn_splits = 8;
    S.splitk_partials = 65536; S.kvg_rows = 16; S.kvg_entry = 32;
    S.win = 64; S.n_layer = 30; S.n_embd = 2816; S.xdim = 8192; S.q_dim = 8192;
    S.kv_dim = 2048; S.max_hd = 512; S.n_ff = 2112; S.n_head = 16; S.n_ctx = 512;
    S.n_vocab = 262144; S.logit_rows = 16; S.n_batch = 64;
    S.k_bytes = S.v_bytes = 56623104;
    S.kvg = true; S.kvg_layers = 29; S.kvg_row = 221184;
    S.moe_gemma = true; S.n_ff_exp = 704;
    S.tc2 = true; S.xh_cap = 16384;
    S.n_expert = 128; S.moe_used = 8; S.twin = true;
    return S;
}

static void test_gpu_inst_rows(void) {
    static const struct { const char *name; uint64_t bytes; } want[] = {
        { "kc", 56623104 }, { "vc", 56623104 }, { "kvg_tab", 928 }, { "kvg_dev", 3538944 },
        { "kvg_pos", 64 }, { "x", 720896 }, { "xb", 2097152 }, { "xb2", 2097152 },
        { "q", 2097152 }, { "kt", 524288 }, { "vt", 524288 }, { "hb", 540672 },
        { "hb2", 540672 }, { "att", 2097152 }, { "vcol_pos", 256 }, { "vcol_kcp", 512 },
        { "vcol_vcp", 512 }, { "attn_part", 16842752 }, { "logits", 16777216 }, { "xsc", 256 },
        { "xh", 2097152 }, { "pos_dev", 4 }, { "moe_logits", 32768 }, { "moe_eout", 720896 },
        { "moe_sel", 2048 }, { "moe_selw", 2048 }, { "moe_hb", 360448 }, { "moe_hb2", 360448 },
        { "moe_gath", 720896 }, { "moe_dout", 720896 }, { "moe_gidx", 2048 }, { "moe_gw", 2048 },
        { "moe_gpos", 2048 }, { "moe_gsel", 2048 }, { "moe_slots", 5767168 }, { "g_scr", 3604480 },
    };
    const int nw = (int)(sizeof want / sizeof *want);
    model_gpu_inst_shape S = gemma4_26b_shape();
    model_gpu_row r[MGB_COUNT];
    int n = model_gpu_inst_rows(&S, r);
    ck(n == nw, "gemma-4-26B's second slot: the table has the 36 allocations measured before it existed");
    int same = n == nw;
    for (int i = 0; same && i < n; i++)
        same = !strcmp(model_gpu_buf_name(r[i].id), want[i].name) && r[i].bytes == want[i].bytes;
    ck(same, "... each one's name and bytes, in the measured order");
    ck(model_gpu_inst_bytes(&S) == 176044516ull, "... 176,044,516 bytes in all");
    // the conditional rows, each on its own condition
    model_gpu_inst_shape T = S;
    T.v_shared = true;
    n = model_gpu_inst_rows(&T, r);
    ck(n == nw - 1 && r[1].id == MGB_KVG_TAB, "an absorbed-MLA cache (V is K's rows) allocates no vc");
    T = S; T.k_bytes = 0; T.v_bytes = 0;
    n = model_gpu_inst_rows(&T, r);
    ck(r[0].bytes == 256 && r[1].bytes == 256, "a device split with no KV rows allocates the 256-byte stand-ins");
    T = S; T.kvg = false;
    ck(model_gpu_inst_rows(&T, r) == nw - 3, "the KV gather off: its three rows go");
    T = S; T.twin = false; T.limb = true;
    n = model_gpu_inst_rows(&T, r);
    int lq = -1;
    for (int i = 0; i < n; i++) if (r[i].id == MGB_MOE_LQ) lq = i;
    ck(n == nw - 3 + 4 && lq >= 0 && r[lq].bytes == 64ull * 2816 * 3 && r[lq + 1].bytes == 4ull * 64 * 88,
       "moe-limb: four rows at the wider expert input (n_embd here), max(window, picks) columns");
    T = S; T.qwen35 = true; T.q35_mixdim = 16384; T.q35_convdim = 8192; T.ssm_inner = 4096;
    T.ssm_v_heads = 32; T.q35_hist = 0; T.q35_state = 1000;
    n = model_gpu_inst_rows(&T, r);
    int hist = -1;
    for (int i = 0; i < n; i++) if (r[i].id == MGB_Q35_HIST) hist = i;
    ck(n == nw + 10 && hist >= 0 && r[hist].bytes == 4 && r[hist + 1].bytes == 4000,
       "qwen35: ten recurrent rows; an empty conv history still allocates one float");
    T = S; T.n_expert = 0; T.moe_gemma = false; T.twin = false;
    ck(model_gpu_inst_rows(&T, r) == 22, "a dense model: no MoE rows and no gemma-4 scratch");
    T = S; T.mtp = true; T.mtp_hcd = 2816; T.mtp_snap = true; T.snap_rows = 8; T.q35_state = 10; T.q35_hist = 0;
    n = model_gpu_inst_rows(&T, r);
    ck(n == nw + 9 && r[8].id == MGB_MTP_H && r[8].bytes == 4ull * 64 * 2816 &&
       r[15].id == MGB_SNAP_STATE && r[15].bytes == 4ull * 10 * 8 && r[16].bytes == 4ull * 8,
       "a NextN/MTP block on the device: seven rows after xb2, and a qwen35 verify's two snapshot rows");
    model_gpu_row b[4];
    ck(model_gpu_batch_rows(64, 262144, b) == 4 && b[0].bytes == 4ull * 64 * 262144 && b[3].bytes == 512,
       "the gate batch: MVB logit rows, positions and KV row offsets");
}

// R3.82.6 PR-B: pure allowance, table-driven window, gate-batch charge, and
// header-shape == loader-shape parity on a real fixture without a GPU.
// A resident, unpruned Qwen4's opt-in by-expert scratch must land in the
// same instance table charged by fit and allocated by the CUDA loader.
static void test_qwen4_iq_twin(void) {
    model_t *m = calloc(1, sizeof *m);
    ck(m != NULL, "IQ twin: allocate fit model");
    if (!m) return;
    gguf_tensor bank[3] = { { .type = T_IQ2_S, .scale = 1 }, { .type = T_IQ3_XXS, .scale = 1 },
                            { .type = T_IQ3_S, .scale = 1 } };
    layer_t layer = { .is_moe = true, .n_expert = 256,
                      .ffn_gate_exps = &bank[0], .ffn_up_exps = &bank[1], .ffn_down_exps = &bank[2] };
    m->qwen4_text_export = true;
    m->n_layer = 1;
    m->layers = &layer;
    m->n_expert = 256;
    m->n_expert_used = 8;
    m->n_embd = 2048;
    m->n_ff = 512;
    m->n_ff_exp = 512;
    m->n_vocab = 248320;
    m->n_head = 16;
    m->n_head_kv = 2;
    m->head_dim = 256;
    plat_setenv("RUNNER_MOE_TWIN", "0");
    ck(!model_moe_twin_eligible_plan(m, false), "IQ twin: no opt-in leaves the original fit");
    plat_setenv("RUNNER_MOE_TWIN", "1");
    bool twin = model_moe_twin_eligible_plan(m, false);
    ck(twin, "IQ twin: IQ2_S, IQ3_XXS and IQ3_S banks opt in together");
    ck(!model_moe_twin_eligible_plan(m, true), "IQ twin: CPU experts do not allocate device twins");
#ifdef RUNNER_GPU_CUDA
    ck(gpu_test_moe_twin_iq_bindings(T_IQ3_S, 0), "IQ twin: complete module bindings admit the bank");
    ck(!gpu_test_moe_twin_iq_bindings(T_IQ3_S, 7), "IQ twin: missing x7 binding excludes the bank");
#endif
    bank[2].scale = 0.5f;
    ck(!model_moe_twin_eligible_plan(m, false), "IQ twin: a scaled bank keeps its existing path");
    bank[2].scale = 1;
    bank[2].type = T_Q3_K;
    ck(!model_moe_twin_eligible_plan(m, false), "IQ twin: Q3_K bank excludes the model");
    for (uint64_t w = 128; w <= 256; w *= 2) {
        model_gpu_inst_shape shape;
        model_gpu_base_shape(m, 0, w, 33215, w, false, false, false, false,
                             false, false, false, twin, false, false, false,
                             0, 0, 0, 1, 0, NULL, &shape);
        uint64_t raw_on = 0, raw_off = 0;
        uint64_t on = model_gpu_inst_charge(&shape, &raw_on, NULL);
        shape.twin = false;
        uint64_t off = model_gpu_inst_charge(&shape, &raw_off, NULL);
        const uint64_t MiB = 1ull << 20;
        uint64_t slot_bytes = w * 8 * 2048 * 4;
        ck(raw_on - raw_off == slot_bytes + w * 8 * 2 * 4,
           "IQ twin: exact slot and routing array bytes at W128/W256");
        ck(on - off == slot_bytes || on - off == slot_bytes + 2 * MiB,
           "IQ twin: exact driver rounding at W128/W256");
    }
    plat_setenv("RUNNER_MOE_TWIN", "");
    model_gpu_inst_shape shape;
    model_gpu_base_shape(m, 0, 128, 33215, 128, false, false, false, false,
                         false, false, false, false, false, false, false,
                         0, 0, 0, 1, 0, NULL, &shape);
    bank[2].type = T_IQ3_S;
    ck(!model_gpu_qwen4_twin_fit(m, &shape, 1, UINT64_MAX) && !shape.twin,
       "IQ twin default: mixed IQ keeps fused scratch");
    bank[0].type = bank[2].type = T_IQ3_XXS;
    bank[1].has_scale_companion = true;
    ck(!model_gpu_qwen4_twin_fit(m, &shape, 1, UINT64_MAX) && !shape.twin,
       "IQ twin default: a header-only scale companion excludes the roster");
    plat_setenv("RUNNER_MOE_TWIN", "1");
    ck(!model_moe_twin_eligible_plan(m, false),
       "IQ twin opt-in: a header-only scale companion also excludes the roster");
    bank[1].has_scale_companion = false;
    plat_setenv("RUNNER_MOE_TWIN", "0");
    ck(!model_gpu_qwen4_twin_fit(m, &shape, 1, UINT64_MAX) && !shape.twin,
       "IQ twin default: explicit 0 keeps fused scratch");
    plat_setenv("RUNNER_MOE_TWIN", "");
    m->cpu_moe = true;
    ck(!model_gpu_qwen4_twin_fit(m, &shape, 1, UINT64_MAX) && !shape.twin,
       "IQ twin default: host expert placement keeps fused scratch");
    m->cpu_moe = false;
    model_gpu_inst_shape with_twin = shape;
    with_twin.twin = true;
    uint64_t delta = model_gpu_inst_charge(&with_twin, NULL, NULL) -
                     model_gpu_inst_charge(&shape, NULL, NULL);
    ck(delta == 8 * (1ull << 20) || delta == 10 * (1ull << 20),
       "IQ twin default: exact W128 driver-rounded scratch");
    ck(!model_gpu_qwen4_twin_fit(m, &shape, 2, 2 * delta - 1) && !shape.twin,
       "IQ twin default: one byte short keeps the original full shape");
    ck(model_gpu_qwen4_twin_fit(m, &shape, 2, 2 * delta) == 2 * delta && shape.twin,
       "IQ twin default: two slots charge the whole measured workspace");
    // v9A (IQ3_XXS + IQ3_S) and Q2_K (Q2_K + Q4_K + Q5_K) default twin fit & opt-in plan
    shape.twin = false;
    bank[0].type = T_IQ3_XXS; bank[1].type = T_IQ3_XXS; bank[2].type = T_IQ3_S;
    ck(model_gpu_qwen4_twin_fit(m, &shape, 1, delta) == delta && shape.twin,
       "IQ twin default: IQ3_XXS + IQ3_S (v9A) takes default twin fit");
    shape.twin = false;
    bank[0].type = T_Q2_K; bank[1].type = T_Q4_K; bank[2].type = T_Q5_K;
    ck(model_gpu_qwen4_twin_fit(m, &shape, 1, delta) == delta && shape.twin,
       "Qwen4 Q2_K default: Q2_K + Q4_K + Q5_K takes default twin fit");
    plat_setenv("RUNNER_MOE_TWIN", "1");
    ck(model_moe_twin_eligible_plan(m, false),
       "Qwen4 Q2_K opt-in: T_Q2_K admitted by model_moe_twin_eligible_plan");
    plat_setenv("RUNNER_MOE_TWIN", "0");
    free(m);
}

static void test_gpu_inst_charge_and_window(const char *fixture) {
    model_gpu_inst_shape S = gemma4_26b_shape();
    uint64_t raw = 0, allow = 0;
    uint64_t total = model_gpu_inst_charge(&S, &raw, &allow);
    // Pure 2 MiB granule allocation-rounding allowance (large rows round to
    // 2 MiB, small rows pack into 2 MiB pages): exact value for gemma-4-26B.
    ck(raw == 176044516ull && total == raw + allow, "inst charge: raw + allowance sum");
    ck(allow == 4310556ull,
       "inst charge: gemma-4-26B 2 MiB granule allowance equals 4310556 bytes");
    // Monotonicity across KV growth crossing the 1 MiB large-row threshold
    model_gpu_inst_shape A = S;
    A.k_bytes = (1ull << 20) - 512; A.v_bytes = A.k_bytes;
    model_gpu_inst_shape B = S;
    B.k_bytes = (1ull << 20); B.v_bytes = B.k_bytes;
    ck(model_gpu_inst_charge(&B, NULL, NULL) >= model_gpu_inst_charge(&A, NULL, NULL),
       "inst charge: monotonic across the 1 MiB large-row threshold");
    // Gate batch charge (--parallel > 1)
    uint64_t braw = 0, ballow = 0;
    uint64_t btot = model_gpu_batch_charge(64, 262144, &braw, &ballow);
    ck(braw == 4ull * 64 * 262144 + 64 * 4 + 2 * 64 * 8 && btot == braw + ballow && ballow > 0,
       "batch charge: 67 MB gate batch + allowance");
    // Table-driven prompt window: exact 1-byte boundaries and limb delta
    model_gpu_inst_shape S128 = S; S128.win = 128;
    uint64_t delta128 = model_gpu_inst_charge(&S128, NULL, NULL) - total;
    ck(delta128 > 0, "window for shape: 128 cols costs more than 64");
    ck(model_gpu_window_for_shape(&S, 0, 1, 512, 0) == 64,
       "window for shape: zero spare stays at 64");
    ck(model_gpu_window_for_shape(&S, delta128 - 1, 1, 512, 0) == 64,
       "window for shape: one byte short of 128 stays at 64");
    ck(model_gpu_window_for_shape(&S, delta128, 1, 512, 0) == 128,
       "window for shape: exact spare for 128 picks 128");
    ck(model_gpu_window_for_shape(&S, delta128, 2, 512, 0) == 64,
       "window for shape: two slots need 2x spare for 128");
    ck(model_gpu_window_for_shape(&S, delta128 * 2, 2, 512, 0) == 128,
       "window for shape: 2x spare gives 128 for two slots");
    // Limb adds its 4 rows directly to the table (no apart-charge)
    model_gpu_inst_shape Sl = S; Sl.limb = true;
    uint64_t c_no_limb = model_gpu_inst_charge(&S, NULL, NULL);
    uint64_t c_limb = model_gpu_inst_charge(&Sl, NULL, NULL);
    ck(c_limb > c_no_limb, "inst charge: limb adds its 4 rows directly through the table");
    // Builder arithmetic parity on test.gguf: header fit vs model_gpu_base_shape
    // on a loaded model_t given identical route flags (CPU-only; real loader
    // flag parity is checked field-by-field in tests/test_cuda_fit_hybrid.py).
    if (fixture) {
        gguf_file g;
        if (gguf_open_header(&g, fixture)) {
            model_fit f = {0};
            ck(model_fit_report(&g, 512, 0, false, NULL, GPU_AUTO, &f), "builder arithmetic: header report");
            f.gpu_cc_major = 8;
            ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false), "builder arithmetic: header fit");
            ck(!f.gpu_tc2_assumed, "builder arithmetic: explicit cc_major clears tc2_assumed");
            model_params mp;
            memset(&mp, 0, sizeof mp);
            mp.n_ctx = 512; mp.n_batch = 64; mp.gpu_mode = GPU_OFF;
            model_t m;
            if (model_load(&m, fixture, &mp)) {
                uint64_t kb = model_k_boundary_bytes(&m, m.n_layer);
                uint64_t vb = model_v_boundary_bytes(&m, m.n_layer);
                uint64_t kvg_row = 0;
                for (int l = 0; l < m.n_layer; l++)
                    kvg_row += model_k_row_bytes(&m, l) + model_v_row_bytes_own(&m, l);
                model_gpu_inst_shape Sm;
                model_gpu_base_shape(&m, (uint64_t)model_rec_count(&m), GPU_WINDOW_MIN,
                                     512, 64, false, false, false, true, false, false,
                                     true, false, false, false, false, 0,
                                     kb, vb, (uint64_t)m.n_layer, kvg_row, NULL, &Sm);
                uint64_t mraw = 0, mallow = 0;
                model_gpu_inst_charge(&Sm, &mraw, &mallow);
                ck(f.gpu_inst_raw == mraw && f.gpu_inst_allow == mallow,
                   "builder arithmetic: header fit equals model_gpu_base_shape on loaded model_t given identical flags");
                model_free(&m);
            } else {
                ck(0, "builder arithmetic: test.gguf loads");
            }
            gguf_close(&g);
        }
    }
}

#include "test_stdout.h"

// R22.13 PR 3d + R22.16 PR 4 + R3.82.6 PR-B: pin the 11 resident QSA rows and
// 8 paged QSA staging rows in model_gpu_inst_rows (with bounded qsa_kraw_cap
// and compacted MGB_ATT), and verify model_gpu_base_shape populates the QSA
// fields for dense, partial-split, full-offload, and paged shapes.
static void test_gpu_qsa_inst_rows(void) {
    model_gpu_inst_shape S = gemma4_26b_shape();
    model_gpu_row r0[MGB_COUNT];
    int n0 = model_gpu_inst_rows(&S, r0);
    uint64_t b0 = model_gpu_inst_bytes(&S);

    const uint64_t slots = 10, n_ctx = 33215, ratio = 4, D = 128, H = 4;
    const uint64_t G = n_ctx / ratio + 1;   // 8304
    const uint64_t kraw_cap = (uint64_t)model_qsa_kraw_cap((int)n_ctx, 512, (int)ratio);
    model_gpu_inst_shape T = S;
    T.n_ctx = n_ctx;
    uint64_t base_at_ctx = model_gpu_inst_bytes(&T);
    T.qsa_dev_slots = slots;
    T.qsa_dim = D;
    T.qsa_heads = H;
    T.qsa_groups = G;
    T.qsa_kraw_cap = kraw_cap;

    model_gpu_row r1[MGB_COUNT];
    int n1 = model_gpu_inst_rows(&T, r1);
    ck(n1 == n0 + 11, "qsa inst rows: live resident QSA adds exactly 11 rows to the buffer table");
    const struct { const char *name; uint64_t bytes; } want[11] = {
        { "qsa_kraw",   4ull * 10ull * kraw_cap * 128ull },
        { "qsa_kgrp",   4ull * 10ull * 8304ull  * 128ull },
        { "qsa_q",      4ull * 64ull * 4ull     * 128ull },
        { "qsa_k",      4ull * 64ull * 128ull            },
        { "qsa_sc",     4ull * 64ull * 8304ull           },
        { "qsa_keep",   1ull * 64ull * 8304ull           },
        { "qsa_cg",     4ull * 64ull                     },
        { "qsa_cut",    4ull * 64ull                     },
        { "qsa_gap",    4ull * 64ull                     },
        { "qsa_masked", 4ull * 64ull                     },
        { "qsa_fault",  4ull * 64ull                     },
    };
    int k0 = -1;
    for (int i = 0; i < n1; i++) if (r1[i].id == MGB_QSA_KRAW) { k0 = i; break; }
    ck(k0 >= 0 && k0 + 11 <= n1, "qsa inst rows: MGB_QSA_KRAW present with 11 contiguous rows");
    int same = (k0 >= 0 && k0 + 11 <= n1);
    uint64_t qsa_sum = 0;
    for (int i = 0; same && i < 11; i++) {
        same = !strcmp(model_gpu_buf_name(r1[k0 + i].id), want[i].name) &&
               r1[k0 + i].bytes == want[i].bytes;
        qsa_sum += r1[k0 + i].bytes;
    }
    ck(same, "qsa inst rows: all 11 resident row names and byte sizes match in order");
    uint64_t plan_qsa_total = 4ull * slots * (kraw_cap + G) * D +
                              5ull * 64ull * G + 20ull * 64ull +
                              64ull * 4ull * (H + 1ull) * D;
    ck(qsa_sum == plan_qsa_total, "qsa inst rows: 11-row byte sum equals bounded-ring QSA plan total");
    ck(model_gpu_inst_bytes(&T) - base_at_ctx == plan_qsa_total,
       "qsa inst rows: full-table delta equals the 11 QSA rows exactly");

    // Paged QSA: adds 8 staging/mapping rows and compacts MGB_ATT when qsa_all_attn is set
    const uint64_t st_rows = 2052, k_rb = 1024, v_rb = 1024;
    model_gpu_inst_shape Tp = T;
    Tp.qsa_paged = true;
    Tp.qsa_all_attn = true;
    Tp.qsa_stage_rows = st_rows;
    Tp.qsa_stage_k_row = k_rb;
    Tp.qsa_stage_v_row = v_rb;
    Tp.qsa_score_sub = QSA_PAGED_SCORE_SUB;
    Tp.qsa_max_attend = st_rows;
    Tp.qsa_dev_att_bytes = 4ull * (uint64_t)QSA_PAGED_SCORE_SUB * Tp.n_head * st_rows;
    model_gpu_row r2[MGB_COUNT];
    int n2 = model_gpu_inst_rows(&Tp, r2);
    ck(n2 == n0 + 19, "qsa inst rows: paged QSA adds 8 staging rows (19 QSA rows total)");
    const uint64_t ssub = (uint64_t)QSA_PAGED_SCORE_SUB;
    const struct { const char *name; uint64_t bytes; } want_p[8] = {
        { "qsa_stage_k",  st_rows * k_rb      },
        { "qsa_stage_v",  st_rows * v_rb      },
        { "qsa_kv_new_k", Tp.win * k_rb       },
        { "qsa_kv_new_v", Tp.win * v_rb       },
        { "qsa_row_map",  4ull * ssub * st_rows },
        { "qsa_row_pos",  4ull * ssub * st_rows },
        { "qsa_row_len",  4ull * ssub         },
        { "qsa_pos0",     8ull                },
    };
    int kp = -1;
    uint64_t att_bytes = 0;
    for (int i = 0; i < n2; i++) {
        if (r2[i].id == MGB_QSA_STAGE_K) kp = i;
        if (r2[i].id == MGB_ATT) att_bytes = r2[i].bytes;
    }
    ck(kp >= 0 && kp + 8 <= n2, "qsa inst rows: MGB_QSA_STAGE_K present with 8 contiguous rows");
    int same_p = (kp >= 0 && kp + 8 <= n2);
    for (int i = 0; same_p && i < 8; i++) {
        same_p = !strcmp(model_gpu_buf_name(r2[kp + i].id), want_p[i].name) &&
                 r2[kp + i].bytes == want_p[i].bytes;
    }
    ck(same_p, "qsa inst rows: all 8 paged staging row names and byte sizes match in order");
    ck(att_bytes == 4ull * (uint64_t)QSA_PAGED_SCORE_SUB * Tp.n_head * st_rows,
       "qsa inst rows: paged QSA compacts MGB_ATT to score_sub * n_head * max_attend");
    (void)b0;

    // Verify model_gpu_base_shape counts trunk indexed layers below dev_layers,
    // adds the MTP head indexed layer (layers[n_layer]) when mtp is true,
    // leaves QSA off below budget + ratio, and carries paged plan fields into the shape.
    model_t *m = calloc(1, sizeof *m);
    layer_t layers[5];
    memset(layers, 0, sizeof layers);
    gguf_tensor dummy = {0};
    layers[1].idx_wq = &dummy;
    layers[3].idx_wq = &dummy;
    layers[4].idx_wq = &dummy; // MTP head block at index n_layer
    m->n_layer = 4; m->layers = layers;
    m->n_embd = 64; m->n_head = 4; m->n_head_kv = 2; m->head_dim = 16;
    m->n_ff = 128; m->n_vocab = 256;
    m->qsa = true; m->qsa_ratio = 4; m->qsa_budget = 2048;
    m->qwen4_index_heads = 4; m->qwen4_index_dim = 128;
    model_gpu_inst_shape Sd, Sp, Sf, Smtp, Spg;
    model_gpu_base_shape(m, 0, 64, 2048, 64, false, false, false, false, false, false,
                         false, false, false, false, false, 0, 0, 0, 4, 0, NULL, &Sd);
    ck(Sd.qsa_dev_slots == 0 && Sd.qsa_groups == 0 && Sd.qsa_kraw_cap == 0,
       "qsa base shape: dense context (< budget + ratio) leaves QSA off");
    model_gpu_base_shape(m, 0, 64, 33215, 64, false, false, false, false, false, false,
                         false, false, false, false, false, 0, 0, 0, 2, 0, NULL, &Sp);
    ck(Sp.qsa_dev_slots == 1 && Sp.qsa_dim == 128 && Sp.qsa_heads == 4 && Sp.qsa_groups == 8304 &&
       Sp.qsa_kraw_cap == (uint64_t)model_qsa_kraw_cap(33215, 64, 4) && !Sp.qsa_paged,
       "qsa base shape: partial split (dev_layers=2) counts only indexed layers < 2");
    model_gpu_base_shape(m, 0, 64, 33215, 64, false, false, false, false, false, false,
                         false, false, false, false, false, 0, 0, 0, 4, 0, NULL, &Sf);
    ck(Sf.qsa_dev_slots == 2 && Sf.qsa_dim == 128 && Sf.qsa_heads == 4 && Sf.qsa_groups == 8304 &&
       Sf.qsa_kraw_cap == (uint64_t)model_qsa_kraw_cap(33215, 64, 4) && !Sf.qsa_paged,
       "qsa base shape: full split (dev_layers=4, mtp=false) counts trunk indexed layers only");
    model_gpu_base_shape(m, 0, 64, 33215, 64, true, false, false, false, false, false,
                         false, false, false, false, false, 0, 0, 0, 4, 0, NULL, &Smtp);
    ck(Smtp.qsa_dev_slots == 3 && Smtp.qsa_dim == 128 && Smtp.qsa_heads == 4 && Smtp.qsa_groups == 8304 &&
       Smtp.qsa_kraw_cap == (uint64_t)model_qsa_kraw_cap(33215, 64, 4) && !Smtp.qsa_paged,
       "qsa base shape: full split with mtp=true includes MTP head QSA slot (2 + 1 = 3)");
    qsa_kv_plan qp = model_qsa_kv_plan(2, 131072, 64, 4, 4, 2048, 4, 128,
                                       1024, 1024, 2ull * 131072ull * 2048ull,
                                       1024ull * 1024ull * 1024ull, 1);
    qp.all_attn = true;
    model_gpu_base_shape(m, 0, 64, 131072, 64, false, false, false, false, false, false,
                         false, false, false, false, false, 0, 0, 0, 4, 0, &qp, &Spg);
    ck(Spg.qsa_paged && Spg.qsa_all_attn && Spg.qsa_stage_rows == (uint64_t)qp.stage_rows &&
       Spg.qsa_score_sub == (uint64_t)qp.score_sub && Spg.qsa_max_attend == (uint64_t)qp.max_attend &&
       Spg.qsa_kraw_cap == (uint64_t)qp.kraw_cap,
       "qsa base shape: paged qsa_kv_plan populates staging and compacted-att fields");

    // Verify model_gpu_qsa_hot_fit geometry guards:
    // - Published ratio=4, budget=2048 -> gb=512 -> 2*gb=1024 <= 1024 and ratio+1=5 <= mvb(64): admitted.
    // - Oversized 2-query union: ratio=4, budget=2052 -> gb=513 -> 2*gb=1026 > 1024: declined.
    // - Boundary tail: ratio=63, budget=126 -> ratio+1=64 == mvb(64): admitted.
    // - Oversized tail: ratio=64, budget=128 -> ratio+1=65 > mvb(64): declined.
    {
        model_gpu_inst_shape Sh = Spg;
        uint64_t c_ok = model_gpu_qsa_hot_fit(m, &Sh, 1, 1024ull * 1024ull * 1024ull);
        ck(c_ok > 0 && Sh.qsa_hot_slots == 2 && Sh.qsa_hot_groups == 1024 &&
           Sh.qsa_hot_rows == 1024ull * 4ull + Sh.mvb,
           "qsa hot fit: published ratio=4 budget=2048 (2*gb=1024) admitted");

        m->qsa_budget = 2052;
        model_gpu_inst_shape S_big_gb = Spg;
        uint64_t c_big_gb = model_gpu_qsa_hot_fit(m, &S_big_gb, 1, 1024ull * 1024ull * 1024ull);
        ck(c_big_gb == 0 && S_big_gb.qsa_hot_slots == 0 && S_big_gb.qsa_hot_groups == 0,
           "qsa hot fit: 2*gb=1026 > 1024 declined cleanly");

        int r_edge = (int)Spg.mvb - 1;
        m->qsa_ratio = r_edge; m->qsa_budget = 2 * r_edge;
        model_gpu_inst_shape S_rok = Spg;
        (void)model_gpu_qsa_hot_fit(m, &S_rok, 1, 1024ull * 1024ull * 1024ull);
        ck(S_rok.qsa_hot_slots == 2 && S_rok.qsa_hot_groups == 4 &&
           S_rok.qsa_hot_rows == 4ull * (uint64_t)r_edge + S_rok.mvb,
           "qsa hot fit: ratio == mvb-1 (ratio+1 == mvb) admitted");

        m->qsa_ratio = r_edge + 1; m->qsa_budget = 2 * (r_edge + 1);
        model_gpu_inst_shape S_rhi = Spg;
        uint64_t c_rhi = model_gpu_qsa_hot_fit(m, &S_rhi, 1, 1024ull * 1024ull * 1024ull);
        ck(c_rhi == 0 && S_rhi.qsa_hot_slots == 0,
           "qsa hot fit: ratio == mvb (ratio+1 > mvb) declined cleanly");
    }
    free(m);
}

// R22.13 PR 3d / R22.16 PR 4: model_qsa_kv_plan is the one shared QSA
// placement and memory formula consumed by cuda.c and --info fit.
static void test_qsa_kv_plan(void) {
    const uint64_t GiB = 1024ull * 1024ull * 1024ull;
    const uint64_t vram_16g = 14ull * GiB; // ~14 GiB offload budget on a 16 GB card
    // Qwen4-35B-A3B geometry: 10 QSA layers, n_head=16, kv_dim=512, R=4, budget=2048, H=4, D=128
    const uint64_t k_f16 = 512ull * 2ull, v_f16 = 512ull * 2ull;
    const uint64_t k_fp4 = (512ull / 16ull) * 9ull, v_fp4 = k_fp4;
    const uint64_t k_f32 = 512ull * 4ull, v_f32 = 512ull * 4ull;

    // Dense context (< budget + ratio): QSA inactive
    qsa_kv_plan p_dense = model_qsa_kv_plan(10, 2048, 512, 16, 4, 2048, 4, 128,
                                            k_f16, v_f16, 10ull * 2048ull * (k_f16 + v_f16), vram_16g, 1);
    ck(!p_dense.live && p_dense.mode == QSA_KV_RESIDENT &&
       p_dense.dev_qsa_fixed == 0 && p_dense.dev_qsa_per_col == 0 && p_dense.host_qsa_bytes == 0,
       "qsa plan: inactive below budget + ratio");

    // Exact resident cost + bounded raw-key ring aligned to ratio at 33215 (one formula)
    uint64_t flat_33k = 10ull * 33215ull * (k_f16 + v_f16);
    qsa_kv_plan p_33k = model_qsa_kv_plan(10, 33215, 512, 16, 4, 2048, 4, 128,
                                          k_f16, v_f16, flat_33k, vram_16g, 1);
    uint64_t G = 33215ull / 4ull + 1ull;   // 8304
    uint64_t kraw_cap = (uint64_t)model_qsa_kraw_cap(33215, 512, 4);
    uint64_t want_fixed = 4ull * 10ull * (kraw_cap + G) * 128ull +
                          5ull * 64ull * G + 20ull * 64ull;
    uint64_t want_col   = 4ull * (4ull + 1ull) * 128ull;
    uint64_t want_host  = 4ull * 10ull * (kraw_cap + G) * 128ull;
    ck(p_33k.live && p_33k.mode == QSA_KV_RESIDENT && p_33k.vram_budget == vram_16g &&
       (uint64_t)p_33k.kraw_cap == kraw_cap && kraw_cap < 33215ull && kraw_cap % 4ull == 0,
       "qsa plan: bounded raw-key ring aligned to ratio and budget recorded");
    ck(p_33k.dev_qsa_fixed == want_fixed && p_33k.dev_qsa_per_col == want_col &&
       p_33k.host_qsa_bytes == want_host,
       "qsa plan: fixed, per_col and host_qsa_bytes match bounded ring + group keys + ATT_COLS scratch");

    // 4K f16 on 16 GB card: small KV + att fits resident
    uint64_t flat_4k = 10ull * 4096ull * (k_f16 + v_f16);
    qsa_kv_plan p_4k = model_qsa_kv_plan(10, 4096, 512, 16, 4, 2048, 4, 128,
                                         k_f16, v_f16, flat_4k, vram_16g, 1);
    ck(p_4k.live && p_4k.mode == QSA_KV_RESIDENT && p_4k.stage_kv_bytes == 0,
       "qsa plan: 4K f16 stays resident on 16 GB card");

    // 128K f32 on 16 GB card: 5 GiB KV + 512 MiB att > 25% of 14 GiB -> paged
    uint64_t flat_128k_f32 = 10ull * 131072ull * (k_f32 + v_f32);
    qsa_kv_plan p_128k = model_qsa_kv_plan(10, 131072, 512, 16, 4, 2048, 4, 128,
                                           k_f32, v_f32, flat_128k_f32, vram_16g, 1);
    ck(p_128k.live && p_128k.mode == QSA_KV_PAGED && p_128k.stage_rows == QSA_STAGE_ROWS_MAX,
       "qsa plan: 128K f32 switches to paged on 16 GB card");

    // 1M (1048576) on 16 GB card: paged even for fp4 (because resident g->att alone is 4 GiB),
    // and total QSA+stage+att VRAM stays well under 1.5 GiB
    uint64_t flat_1m_fp4 = 10ull * 1048576ull * (k_fp4 + v_fp4);
    qsa_kv_plan p_1m = model_qsa_kv_plan(10, 1048576, 512, 16, 4, 2048, 4, 128,
                                         k_fp4, v_fp4, flat_1m_fp4, vram_16g, 1);
    uint64_t total_1m_vram = p_1m.dev_att_bytes + p_1m.dev_qsa_fixed +
                             GPU_WINDOW_MIN * p_1m.dev_qsa_per_col + p_1m.stage_kv_bytes;
    ck(p_1m.live && p_1m.mode == QSA_KV_PAGED && p_1m.score_sub == QSA_PAGED_SCORE_SUB &&
       p_1m.dev_att_bytes == 4ull * QSA_PAGED_SCORE_SUB * 16ull * 2052ull &&
       total_1m_vram < 1500ull * 1024ull * 1024ull,
       "qsa plan: 1M context pages with compacted att (~2 MiB) and < 1.5 GiB total QSA VRAM");

    // Explicit env overrides
#ifndef _WIN32
    setenv("RUNNER_TEST_QSA_PAGED", "1", 1);
    qsa_kv_plan p_force_on = model_qsa_kv_plan(10, 4096, 512, 16, 4, 2048, 4, 128,
                                               k_f16, v_f16, flat_4k, vram_16g, 1);
    ck(p_force_on.mode == QSA_KV_PAGED && p_force_on.forced && p_force_on.stage_rows == 4096,
       "qsa plan: RUNNER_TEST_QSA_PAGED=1 forces paged at 4K with stage_rows == n_ctx");
    setenv("RUNNER_TEST_QSA_PAGED", "0", 1);
    qsa_kv_plan p_force_off = model_qsa_kv_plan(10, 1048576, 512, 16, 4, 2048, 4, 128,
                                                k_fp4, v_fp4, flat_1m_fp4, vram_16g, 1);
    ck(p_force_off.mode == QSA_KV_RESIDENT && p_force_off.forced,
       "qsa plan: RUNNER_TEST_QSA_PAGED=0 forces resident at 1M");
    unsetenv("RUNNER_TEST_QSA_PAGED");
#endif
}

// Host oracle for the device's byte addresses. A selected group survives
// an earlier miss. Then a row in that group is written at the same position
// with new bytes, as happens when a speculative token is rejected.
static void test_qsa_stage_delta(void) {
    // Two distant misses and a short tail. Check the packed wire layout
    // against canonical byte addresses, including an independently sized V.
    const int misses[] = {1, 3}, slots[] = {-1, 0, -1, 4};
    const uint32_t dest[] = {0, 1, 2, 3, 16, 17, 18, 19, 20, 21};
    enum { ROWS = 10, K = 6, V = 3 };
    uint8_t keys[22 * K], values[22 * V];
    uint32_t frame[(sizeof(dest) + ROWS * (K + V) + 3) / 4];
    for (size_t i = 0; i < sizeof(keys); i++) keys[i] = (uint8_t)(i + 1);
    for (size_t i = 0; i < sizeof(values); i++) values[i] = (uint8_t)(255 - i);
    const int source[] = {4, 5, 6, 7, 12, 13, 14, 15, 20, 21};
    uint8_t *wire = (uint8_t *)frame;
    size_t bytes = qsa_stage_pack(wire, keys, values, K, V, 4, misses, 2, slots, 20, 20, 2);
    bool packed = bytes == sizeof(dest) + ROWS * (K + V) && !memcmp(frame, dest, sizeof dest);
    for (int i = 0; i < ROWS; i++) {
        packed &= !memcmp(wire + sizeof(dest) + i * K, keys + source[i] * K, K);
        packed &= !memcmp(wire + sizeof(dest) + ROWS * K + i * V, values + source[i] * V, V);
    }
    ck(packed, "qsa pack: exact index, K and V spans with disjoint misses and short tail");
    bytes = qsa_stage_pack(wire, keys, NULL, K, 0, 4, NULL, 0, NULL, 20, 20, 2);
    ck(bytes == 2 * (sizeof(uint32_t) + K) && frame[0] == 20 && frame[1] == 21 &&
       !memcmp(wire + 2 * sizeof(uint32_t), keys + 20 * K, 2 * K),
       "qsa pack: a tail-only upload omits the absent V plane");
    ck(qsa_stage_pack(NULL, NULL, NULL, K, V, 4, NULL, 0, NULL, 0, 0, 0) == 0,
       "qsa pack: all hits and no tail need no upload");

    ck(qsa_stage_quota(16384, 4, 10, 512) == 398 &&
       qsa_stage_quota(16384, 4, 11, 512) == 358 &&
       qsa_stage_quota(2052, 4, 10, 512) == 0,
       "qsa delta: 1M ten/eleven layer quotas and small staging fallback");

    enum { R = 4, N = 8 };
    qsa_stage_slab slab = {0, 2, 4, 5};
    int tags[4] = { 2, 5, 2, 3 };
    int index[N], pick[3], miss[3];
    for (int i = 0; i < N; i++) index[i] = -1;
    const uint8_t keep[N] = { 0, 1, 0, 0, 1, 1, 0, 0 };
    uint8_t host[N * R], device[6 * R] = {0};
    for (int i = 0; i < N * R; i++) host[i] = (uint8_t)(i + 1);
    memcpy(device, host + 2 * R, R);
    memcpy(device + R, host + 5 * R, R);
    qsa_stage_delta d;
    bool ok = qsa_stage_select(slab, tags, keep, 0, N, 3, index, pick, miss, &d);
    ck(ok && d.count == 3 && d.missed == 2 && pick[0] == 1 && pick[1] == 4 && pick[2] == 5 &&
       index[1] == 0 && index[4] == 4 && index[5] == 1 &&
       tags[2] == 2 && tags[3] == 3,
       "qsa delta: chronological map, late hit pinned, another layer untouched");
    if (!ok) return;
    for (int i = 0; i < d.missed; i++)
        memcpy(device + index[miss[i]] * R, host + miss[i] * R, R);
    bool identical = true;
    for (int i = 0; i < d.count; i++) {
        int g = pick[i];
        if (memcmp(device + index[g] * R, host + g * R, R)) identical = false;
        index[g] = -1;
    }
    ck(identical, "qsa delta: cached and staged group bytes match the host");

    // Rewind into the middle of group 5 and overwrite its rejected row.
    int pos = 5 * R + 1;
    host[pos] ^= 0x80;
    ok = qsa_stage_select(slab, tags, keep, 0, N, 3, index, pick, miss, &d);
    ck(ok && d.missed == 1 && device[index[5] * R + pos % R] != host[pos],
       "qsa delta negative: skipping invalidation serves stale bytes");
    for (int i = 0; i < d.count; i++) index[pick[i]] = -1;
    qsa_stage_invalidate(tags, slab.count, pos / R, pos / R + 1);
    ok = qsa_stage_select(slab, tags, keep, 0, N, 3, index, pick, miss, &d);
    ck(ok && d.missed == 2 && miss[0] == 4 && miss[1] == 5,
       "qsa delta: overwrite invalidates the intersecting complete group");
    if (!ok) return;
    for (int i = 0; i < d.missed; i++)
        memcpy(device + index[miss[i]] * R, host + miss[i] * R, R);
    ck(device[index[5] * R + pos % R] == host[pos],
       "qsa delta: rewound position reads the new byte");
    qsa_stage_invalidate(tags, 4, 2, N);
    ck(tags[0] == 1 && tags[1] == -1 && tags[2] == -1 && tags[3] == -1,
       "qsa delta: a host rewrite drops the suffix across all layers");
}

static void test_qsa_handover_scratch(void) {
    model_t *m = calloc(1, sizeof *m);
    ck(m != NULL, "qsa handover: alloc");
    // Inactive QSA (no qsa_kraw): no-op, leaves scratch NULL
    ck(model_qsa_ensure_cpu_scratch(m) && !m->qsa_score && !m->qsa_keep,
       "qsa handover: inactive QSA leaves scratch NULL");
    // Live QSA handed over from full-offload CUDA (qsa_kraw set, score/keep NULL):
    // allocates both buffers and is idempotent on repeat calls
    float dummy_kraw = 0.0f;
    m->qsa_kraw = &dummy_kraw;
    m->n_batch = 8;
    m->qsa_groups = 16;
    ck(model_qsa_ensure_cpu_scratch(m) && m->qsa_score != NULL && m->qsa_keep != NULL,
       "qsa handover: allocates score and keep on GPU->CPU hand-over");
    float *sc0 = m->qsa_score;
    uint8_t *kp0 = m->qsa_keep;
    ck(model_qsa_ensure_cpu_scratch(m) && m->qsa_score == sc0 && m->qsa_keep == kp0,
       "qsa handover: idempotent when scratch already present");
    free(m->qsa_score); m->qsa_score = NULL;
    free(m->qsa_keep);  m->qsa_keep  = NULL;
    // Invalid dimensions fail cleanly with NULL pointers
    m->n_batch = 0;
    ck(!model_qsa_ensure_cpu_scratch(m) && !m->qsa_score && !m->qsa_keep,
       "qsa handover: invalid geometry refuses cleanly with NULL pointers");
    free(m);
}
// R3.82.2: a companion is charged once from its header, and only a full
// CUDA split (or no device layers at all) can draft with its MTP head.
static void test_fit_external_mtp(const char *fixture) {
    gguf_file g, ex;
    if (!fixture || !gguf_open_header(&g, fixture)) {
        ck(0, "MTP fit: trunk header opens");
        return;
    }
    if (!gguf_open_header(&ex, "test-fit-mtp.gguf")) {
        ck(0, "MTP fit: companion header opens");
        gguf_close(&g);
        return;
    }
    uint64_t weights = gguf_mapped_size(&g), added = 0;
    for (uint64_t i = 0; i < ex.n_tensors; i++)
        if (!gguf_find_tensor(&g, ex.tensors[i].name)) added += ex.tensors[i].nbytes;
    gguf_close(&ex);
    model_fit plain;
    if (!model_fit_report(&g, 16384, 64, false, NULL, GPU_OFF, &plain)) {
        ck(0, "MTP fit: plain trunk plans");
        gguf_close(&g);
        return;
    }
    plain.n_seq = 4;
    ck(model_fit_gpu(&g, &plain, 1ull << 40, 0, 0, false), "MTP fit: plain trunk fits a large device");
    model_fit base;
    if (!model_fit_report(&g, 16384, 64, true, "test-fit-mtp.gguf", GPU_OFF, &base)) {
        ck(0, "MTP fit: companion binds from the header only");
        gguf_close(&g);
        return;
    }
    ck(added > 0 && base.mtp && base.n_mtp == 1 && base.weights == weights + added,
       "MTP fit: the companion is charged without duplicate trunk tensors");
    ck(base.kv_f16_per_tok == 3 * 2 * 16 * 2 * 2,
       "MTP fit: three 2-head, width-16 f16 KV layers");
    base.n_seq = 4;
    base.available = 1ull << 40;
    ck(model_fit_decide(&base, false).code == FIT_FITS, "MTP fit: host-only drafts allowed");
    model_fit full = base;
    ck(model_fit_gpu(&g, &full, 1ull << 40, 0, 0, false) &&
       full.gpu_layers[FIT_KV_F16] == base.n_layer &&
       full.gpu_weights[FIT_KV_F16] >= plain.gpu_weights[FIT_KV_F16] + added &&
       model_fit_decide(&full, true).code == FIT_FITS,
       "MTP fit: full CUDA split holds the head and permits drafts");
    model_fit partial = base;
    ck(full.gpu_used[FIT_KV_F16] > 1 &&
       model_fit_gpu(&g, &partial, full.gpu_used[FIT_KV_F16] - 1, 0, 0, false) &&
       partial.gpu_layers[FIT_KV_F16] > 0 && partial.gpu_layers[FIT_KV_F16] < base.n_layer &&
       model_fit_decide(&partial, true).code == FIT_MTP_PARTIAL_SPLIT,
       "MTP fit: one byte short of the full CUDA split refuses drafts");
    ck(!strcmp(model_fit_verdict_text(model_fit_decide(&partial, true)), "WILL NOT LOAD"),
       "MTP fit: the partial split has a refusal verdict, not a RAM fit");
    partial.available = 0;
    ck(model_fit_decide(&partial, true).code == FIT_MTP_PARTIAL_SPLIT,
       "MTP fit: partial split refuses even when RAM is unknown");
    model_fit compressed = partial;
    compressed.available = base.available;
    compressed.requested_kv = FIT_KV_FP4;
    ck(compressed.gpu_layers[FIT_KV_F16] > 0 && compressed.gpu_layers[FIT_KV_F16] < base.n_layer &&
       compressed.gpu_layers[FIT_KV_FP4] == base.n_layer &&
       model_fit_decide(&compressed, true).code == FIT_FITS_WITH_KV,
       "MTP fit: requested fp4 can hold the head when f16 only gives a partial split");
    compressed.requested_kv = FIT_KV_F16;
    ck(model_fit_decide(&compressed, true).code == FIT_MTP_PARTIAL_SPLIT,
       "MTP fit: an alternative cache that fits must not hide a refused requested cache");
    compressed.requested_kv = -1;
    ck(model_fit_decide(&compressed, true).code == FIT_UNKNOWN,
       "MTP fit: an unmodelled f32 device cache does not claim to fit");
    model_fit zero = base;
    ck(model_fit_gpu(&g, &zero, 1, 0, 0, false) && zero.gpu_layers[FIT_KV_F16] == 0 &&
       model_fit_decide(&zero, true).code == FIT_FITS &&
       zero.host_need[FIT_KV_F16] == base.weights + base.kv_f16 * (uint64_t)base.n_seq,
       "MTP fit: no device layers, CPU fallback can draft");
    gguf_close(&g);

    // The companion fixture contains the same predictor inline. Its device
    // plan must price the same tensors, and the same partial budget refuses.
    if (!gguf_open_header(&ex, "test-fit-mtp.gguf")) {
        ck(0, "MTP fit: inline head header opens");
        return;
    }
    model_fit inline_head;
    if (model_fit_report(&ex, 16384, 64, true, NULL, GPU_OFF, &inline_head)) {
        inline_head.n_seq = base.n_seq;
        inline_head.available = base.available;
        ck(model_fit_gpu(&ex, &inline_head, 1ull << 40, 0, 0, false) &&
           inline_head.gpu_used[FIT_KV_F16] == full.gpu_used[FIT_KV_F16],
           "MTP fit: inline and external predictor have the same full device charge");
        ck(model_fit_gpu(&ex, &inline_head, full.gpu_used[FIT_KV_F16] - 1, 0, 0, false) &&
           model_fit_decide(&inline_head, true).code == FIT_MTP_PARTIAL_SPLIT,
           "MTP fit: an inline head also refuses partial CUDA");
    } else ck(0, "MTP fit: inline head binds from the header");
    gguf_close(&ex);
}

// Four trunk blocks (one QSA), one NextN (another QSA), D=8, ratio=4,
// top_k=8. For ctx256/b64, raw ring cap=256, groups=65. Each slot
// allocates 4*8*(256+65)=10272 bytes (Kraw and Kgrp, not score scratch).
static void test_qwen4_mtp_fit(void) {
    gguf_file g;
    if (!gguf_open_header(&g, "test-fit-qwen4mtp.gguf")) {
        ck(0, "Qwen4 MTP fit: fixture header opens");
        return;
    }
    for (int mtp = 0; mtp <= 1; mtp++) {
        model_fit f;
        if (!model_fit_report(&g, 256, 64, mtp != 0, NULL, GPU_OFF, &f)) {
            ck(0, "Qwen4 MTP fit: header binds");
            continue;
        }
        uint64_t index = 10272ull * (1 + mtp);
        ck(f.qsa_index_bytes == index, "Qwen4 MTP fit: exact host index ring and groups");
        f.n_seq = 2;
        // These are header payload prices, not measured VRAM. The default
        // trunk bill is all blk.0..3 tensor bytes (476480). The output and
        // both HC projections are 33152 + 2*8192 = 49536. The predictor's
        // 137344 projection bytes exclude the norms and include its own
        // eh/HC matrices once; the shared output is not duplicated.
        ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false) &&
           f.gpu_layers[FIT_KV_F16] == 4 &&
           f.gpu_weights[FIT_KV_F16] == 476480ull + 49536ull + 137344ull * mtp,
           "Qwen4 MTP fit: output HC and distinct predictor projection bytes");
        ck(f.qsa_index_bytes == index, "Qwen4 MTP fit: device plan retains all host slots");
        uint64_t host_w = f.weights - f.gpu_weights[FIT_KV_F16];
        if (f.sparse) host_w = (uint64_t)((double)host_w * (double)f.hot / (double)f.weights);
        ck(f.host_need[FIT_KV_F16] == host_w + 2 * (f.kv_f16 + index) + f.cpu_mv_bytes,
           "Qwen4 MTP fit: two slots pay the whole host index");
        // --cpu-moe's bound charge prices actual fused mixer views: 12
        // per trunk block, 3 output bindings and 17 head bindings (the
        // two routers still upload), rounded separately to 2 MiB.
        ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, true) &&
           f.gpu_layers[FIT_KV_F16] == 4 &&
           f.gpu_weights[FIT_KV_F16] == (48ull + 3 + 17ull * mtp) * GPU_PLAN_GRAN,
           "Qwen4 MTP fit: bound mixer, output and predictor charges");
    }
    model_fit dense;
    ck(model_fit_report(&g, 8, 8, true, NULL, GPU_OFF, &dense) &&
       dense.qsa_index_bytes == 0, "Qwen4 MTP fit: no index below sparse threshold");
    gguf_close(&g);
}

// Real geometry anchor, not a GPU run: ten indexed trunk layers and
// one indexed head, QSA ratio4/budget2048, HD256, D128 at 1M. The existing
// allocation table must contain the compact 16-column score, not 64 dense
// columns across context, and only sentinel resident KV buffers.
static void test_qsa_paged_mtp_fit(void) {
    model_t *m = calloc(1, sizeof *m);
    layer_t layers[41] = {0};
    gguf_tensor dummy = {0};
    for (int l = 3; l < 40; l += 4) layers[l].idx_wq = &dummy;
    layers[40].idx_wq = &dummy;
    ck(m != NULL, "paged MTP: real-geometry shape allocation");
    if (!m) return;
    m->n_layer = 40; m->layers = layers; m->n_head = 16;
    m->n_head_kv = 2; m->head_dim = 256; m->n_embd = 2048;
    m->n_ff = 512; m->n_vocab = 248320;
    m->qsa = true; m->qsa_ratio = 4; m->qsa_budget = 2048;
    m->qwen4_index_heads = 4; m->qwen4_index_dim = 128;
    const uint64_t ctx = 1048576;
    plat_setenv("RUNNER_TEST_QSA_PAGED", "1");
    qsa_kv_plan qp = model_qsa_kv_plan(11, ctx, 64, 16, 4, 2048, 4, 128,
                                      544, 544, 11 * ctx * 1088, 15800000000ull, 1);
    qp.all_attn = true;
    model_gpu_inst_shape S;
    model_gpu_base_shape(m, 0, 64, ctx, 64, true, false, false, false,
                         false, false, false, false, false, false, false, 0,
                         0, 0, 40, 0, &qp, &S);
    model_gpu_row rows[MGB_COUNT];
    int n = model_gpu_inst_rows(&S, rows);
    uint64_t att = 0, partials = 0, kc = 0, vc = 0, raw = 0, grp = 0;
    for (int i = 0; i < n; i++) {
        if (rows[i].id == MGB_ATT) att = rows[i].bytes;
        if (rows[i].id == MGB_ATTN_PART) partials = rows[i].bytes;
        if (rows[i].id == MGB_KC) kc = rows[i].bytes;
        if (rows[i].id == MGB_VC) vc = rows[i].bytes;
        if (rows[i].id == MGB_QSA_KRAW) raw = rows[i].bytes;
        if (rows[i].id == MGB_QSA_KGRP) grp = rows[i].bytes;
    }
    ck(S.qsa_dev_slots == 11 && S.qsa_paged && S.qsa_all_attn && att == 2101248ull,
       "paged MTP: 1M compact attention 2101248 bytes, 11 slots");
    ck(kc == 256 && vc == 256 && raw == 3244032ull && grp == 1476400640ull,
       "paged MTP: sentinel KV and 11 raw ring/group slots");
    ck(qp.host_qsa_bytes == 1479644672ull && qp.stage_rows == 16384,
       "paged MTP: 11 host index slots, one shared staging pool");
    const uint64_t largest_frame = 2052ull * (2 * 512 * sizeof(f16_t) + sizeof(uint32_t));
    ck(partials == 8454144ull && largest_frame == 4210704ull &&
       largest_frame <= partials && largest_frame <= qp.stage_rows * (qp.k_row_b + qp.v_row_b),
       "paged MTP: existing buffers fit even the largest packed F16 frame");
    qsa_kv_plan two = model_qsa_kv_plan(11, ctx, 64, 16, 4, 2048, 4, 128,
                                       544, 544, 11 * ctx * 1088, 15800000000ull, 2);
    uint64_t stage = 0;
    for (int i = 0; i < n; i++)
        if (rows[i].id >= MGB_QSA_STAGE_K && rows[i].id <= MGB_QSA_POS0) stage += rows[i].bytes;
    ck(stage == 18158152ull &&
       two.stage_kv_bytes == qp.stage_kv_bytes && two.stage_rows == qp.stage_rows &&
       2 * stage == 36316304ull,
       "paged MTP: one unchanged staging allocation per server slot, even with 11 indexed layers");
    gguf_tensor key = {.type = T_BF16, .scale = 1.0f, .nbytes = 33554432};
    gguf_tensor value = {.type = T_BF16, .scale = 1.0f, .nbytes = 8388608};
    layers[1].ple4_key = &key;
    layers[1].ple4_value = &value;
    m->hyper_conn = true;
    m->hc_count = 4;
    m->ple4_layer = 1;
    m->ple4_ngram = 3;
    m->ple4_conv_kernel = 4;
    m->ple4_n_heads = 16;
    m->ple4_head_dim = 128;
    model_ple4_cuda p = model_ple4_cuda_plan(m);
    model_gpu_base_shape(m, 0, 64, ctx, 64, true, false, false, false,
                         false, false, false, false, false, false, false, 0,
                         0, 0, 40, 0, &qp, &S);
    model_gpu_inst_shape host = S;
    uint64_t shared;
    uint64_t charge = model_gpu_ple4_fit(m, &S, 2, UINT64_MAX, &shared);
    uint64_t raw_delta = model_gpu_inst_bytes(&S) - model_gpu_inst_bytes(&host);
#if defined(RUNNER_GPU_CUDA)
    ck(p.frame == 16384 && p.scratch == 40960 && p.history == 294912 && p.weights == 42172416,
       "paged MTP: exact PLE frame, projection scratch, history and shared payload");
    ck(raw_delta == 647168 && gpu_plan_binding_bytes(p.weights, true) == 44040192,
       "paged MTP: fit and load price both rolling PLE history halves once per slot");
    ck(2 * raw_delta + p.weights == 43466752 && shared == 44040192,
       "paged MTP: two slots share the PLE weights");
    S = host;
    ck(charge && !model_gpu_ple4_fit(m, &S, 2, charge - 1, &shared) && !shared &&
       S.ple4_work == 0 && S.ple4_hist == 0,
       "paged MTP: a byte below the PLE charge preserves the original full split");
    ck(model_gpu_ple4_fit(m, &S, 2, charge, &shared) == charge && S.ple4_work,
       "paged MTP: the exact PLE charge admits the device route");
#else
    ck(!p.weights && !raw_delta && !charge && !shared,
       "paged MTP: the unsupported CPU math build keeps PLE on host");
#endif
    m->hyper_conn = false;
    m->ple4_layer = -1;
    // If a head is not indexed it must still get its dense scratch.
    layers[40].idx_wq = NULL;
    qp.all_attn = false;
    model_gpu_base_shape(m, 0, 64, ctx, 64, true, false, false, false,
                         false, false, false, false, false, false, false, 0,
                         ctx * 544, ctx * 544, 40, 0, &qp, &S);
    n = model_gpu_inst_rows(&S, rows);
    for (int i = 0; i < n; i++) if (rows[i].id == MGB_ATT) att = rows[i].bytes;
    ck(att == 4294967296ull && S.qsa_dev_slots == 10 && !S.qsa_all_attn,
       "paged MTP: dense non-indexed head retains full scratch");
    free(m);

    // Actual GGUF header binding and both fit routes: no allocator/device
    // query. The wide toy is rotary-valid (HD64, index128) with q8 and fp4.
    gguf_file g;
    if (!gguf_open_header(&g, "test-fit-qwen4mtp-paged.gguf")) {
        ck(0, "paged MTP: fixture header opens");
        return;
    }
    plat_setenv("RUNNER_QWEN4_CTX_CAP", "1048576");
    for (int mtp = 0; mtp < 2; mtp++) {
        model_fit f;
        plat_setenv("RUNNER_TEST_QSA_PAGED", "1");
        if (!model_fit_report(&g, 1048576, 64, mtp != 0, NULL, GPU_OFF, &f)) {
            ck(0, "paged MTP: 1M header fits for arithmetic only");
            continue;
        }
        uint64_t index = 134513152ull * (1 + mtp);
        ck(f.qsa_index_bytes == index, "paged MTP: host fit counts all bound index slots");
        ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false) &&
           f.qsa_index_bytes == index && f.gpu_layers[FIT_KV_Q8] == 4 &&
           f.gpu_layers[FIT_KV_FP4] == 4 && f.qsa_paged[FIT_KV_Q8] && f.qsa_paged[FIT_KV_FP4],
           "paged MTP: both compressed device fits page all indexed layers");
        ck(f.gpu_inst_raw < 400000000ull && f.qsa_stage_rows[FIT_KV_FP4] == 16384,
           "paged MTP: 1M toy instance has no dense attention or resident head cliff");
        plat_setenv("RUNNER_TEST_QSA_PAGED", "small");
        ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false) &&
           f.qsa_stage_rows[FIT_KV_Q8] == 12 && f.qsa_stage_rows[FIT_KV_FP4] == 12,
           "paged MTP: force one query of staging");
        plat_setenv("RUNNER_TEST_QSA_PAGED", "0");
        ck(model_fit_gpu(&g, &f, 1ull << 40, 0, 0, false) &&
           !f.qsa_paged[FIT_KV_Q8] && f.gpu_inst_raw > 1000000000ull,
           "paged MTP: resident plan retains full-context scratch");
    }
    plat_setenv("RUNNER_QWEN4_CTX_CAP", "1048576");
    plat_setenv("RUNNER_TEST_QSA_PAGED", "auto");
    gguf_close(&g);
}

static void test_qsa_auto_promotion_and_bounded_fit(void) {
    gguf_file g;
    if (!gguf_open_header(&g, "test-fit-qwen4mtp-paged.gguf")) {
        ck(0, "QSA auto-promote/bounded fit: fixture header opens");
        return;
    }
    plat_setenv("RUNNER_QWEN4_CTX_CAP", "1048576");

    // 1. Regression for non-terminating --fit loop when paged QSA cannot achieve
    // full offload even after reducing vram_kgrp_slots to 0 (auto split, !cpu_moe,
    // max_layers == 0, tiny VRAM budget that only admits a partial split).
    {
        model_fit full_p, tight_p;
        plat_setenv("RUNNER_TEST_QSA_PAGED", "1");
        ck(model_fit_report(&g, 1048576, 64, false, NULL, GPU_OFF, &full_p) &&
           model_fit_gpu(&g, &full_p, 1ull << 40, 0, 0, false) &&
           full_p.gpu_layers[FIT_KV_Q8] == 4,
           "QSA bounded fit: full 1M paged reference succeeds");
        // Budget well below full offload even with 0 kgrp slots on GPU, but enough for >= 0 partial split
        uint64_t tiny_budget = full_p.gpu_weights[FIT_KV_Q8] / 2 + full_p.gpu_fixed;
        ck(model_fit_report(&g, 1048576, 64, false, NULL, GPU_OFF, &tight_p) &&
           model_fit_gpu(&g, &tight_p, tiny_budget, 0, 0, false) &&
           tight_p.gpu_layers[FIT_KV_Q8] < 4,
           "QSA bounded fit: tight VRAM budget terminates promptly with partial split instead of looping");
    }

    // 2. Auto-promotion from QSA_KV_RESIDENT to QSA_KV_PAGED when resident KV
    // drops below full offload while paged QSA achieves full 4/4 offload.
    {
        const int ctx = 65536;
        model_fit f_res, f_pag, f_auto_hi, f_auto_mid, f_forced_res;
        plat_setenv("RUNNER_TEST_QSA_PAGED", "0");
        ck(model_fit_report(&g, ctx, 64, false, NULL, GPU_OFF, &f_res) &&
           model_fit_gpu(&g, &f_res, 1ull << 40, 0, 0, false) &&
           !f_res.qsa_paged[FIT_KV_F16] && f_res.gpu_layers[FIT_KV_F16] == 4,
           "QSA auto-promote: forced-resident 64K baseline fits on huge device");
        plat_setenv("RUNNER_TEST_QSA_PAGED", "1");
        ck(model_fit_report(&g, ctx, 64, false, NULL, GPU_OFF, &f_pag) &&
           model_fit_gpu(&g, &f_pag, 1ull << 40, 0, 0, false) &&
           f_pag.qsa_paged[FIT_KV_F16] && f_pag.gpu_layers[FIT_KV_F16] == 4 &&
           f_pag.gpu_used[FIT_KV_F16] < f_res.gpu_used[FIT_KV_F16],
           "QSA auto-promote: paged 64K uses strictly less VRAM than resident 64K");

        const uint64_t res_need = f_res.gpu_used[FIT_KV_F16];
        const uint64_t pag_need = f_pag.gpu_used[FIT_KV_F16];
        // Plenty of VRAM (> 4x KV so initial heuristic picks QSA_KV_RESIDENT, and resident fits 4/4): stays resident
        const uint64_t roomy = res_need * 8;
        plat_setenv("RUNNER_TEST_QSA_PAGED", "auto");
        ck(model_fit_report(&g, ctx, 64, false, NULL, GPU_OFF, &f_auto_hi) &&
           model_fit_gpu(&g, &f_auto_hi, roomy, 0, 0, false) &&
           f_auto_hi.gpu_layers[FIT_KV_F16] == 4 && !f_auto_hi.qsa_paged[FIT_KV_F16],
           "QSA auto-promote: keeps QSA_KV_RESIDENT when resident already achieves full offload");

        // Tighter VRAM (pag_need <= budget < res_need): resident spills layers, so auto promotes to QSA_KV_PAGED (4/4)!
        const uint64_t mid_budget = pag_need + (res_need - pag_need) / 2;
        ck(model_fit_report(&g, ctx, 64, false, NULL, GPU_OFF, &f_auto_mid) &&
           model_fit_gpu(&g, &f_auto_mid, mid_budget, 0, 0, false) &&
           f_auto_mid.gpu_layers[FIT_KV_F16] == 4 && f_auto_mid.qsa_paged[FIT_KV_F16],
           "QSA auto-promote: promotes unforced QSA_KV_RESIDENT to QSA_KV_PAGED to recover full 4/4 offload");

        // Forced RUNNER_TEST_QSA_PAGED=0 at the same mid_budget must NOT promote
        plat_setenv("RUNNER_TEST_QSA_PAGED", "0");
        ck(model_fit_report(&g, ctx, 64, false, NULL, GPU_OFF, &f_forced_res) &&
           model_fit_gpu(&g, &f_forced_res, mid_budget, 0, 0, false) &&
           f_forced_res.gpu_layers[FIT_KV_F16] < 4 && !f_forced_res.qsa_paged[FIT_KV_F16],
           "QSA auto-promote: RUNNER_TEST_QSA_PAGED=0 suppresses promotion and keeps partial split");
    }

    plat_setenv("RUNNER_TEST_QSA_PAGED", "auto");
    gguf_close(&g);
}

int main(int argc, char **argv) {
    test_stdout_by_line();
    gpu_tables_rows_are_whole();
    test_qwen4_checked_geometry();
    test_qwen4_mtp_fit();
    test_gpu_qsa_inst_rows();
    test_qsa_kv_plan();
    test_qsa_paged_mtp_fit();
    test_qsa_auto_promotion_and_bounded_fit();
    test_qsa_stage_delta();
    test_qsa_handover_scratch();
    moe_host_default_table();
    test_gpu_window();
    test_gpu_budget();
    test_gpu_inst_rows();
    test_qwen4_iq_twin();
    test_gpu_inst_charge_and_window(argc > 1 ? argv[1] : NULL);
    test_multislot_is_not_billed_once();
    test_budget_is_never_exceeded();
    test_degenerate_inputs();
    test_clamp();
    test_kv_trade_note();
    test_kv_ring_rows();
    test_fit_gpu(argc > 1 ? argv[1] : NULL);
    test_fit_full_offload(argc > 1 ? argv[1] : NULL);
    test_fit_gpu_boundaries(argc > 1 ? argv[1] : NULL);
    test_gpu_plan();
    test_fit_layer_tables(argc > 1 ? argv[1] : NULL);
    test_fit_external_mtp(argc > 1 ? argv[1] : NULL);
    if (g_fail) { fprintf(stderr, "test-autofit FAILED\n"); return 1; }
    fprintf(stderr, "test-autofit: all checks passed\n");
    return 0;
}
