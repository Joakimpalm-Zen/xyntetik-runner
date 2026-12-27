// Sampler presets and the sampling contract.
//
// Everything here is model-free on purpose: preset selection reads only the
// GGUF's `general.architecture` and `general.name` strings, and sample_pick
// takes a plain logits array, so the whole surface is testable without
// loading weights.
#include "runner.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EQ(a, b) (fabsf((a) - (b)) < 1e-6f)

// The names below are the real `general.name` values read out of the GGUFs in
// models/ — matching is only worth testing against strings that ship.
static void test_preset_selection(void) {
    const sampler_preset *p;

    p = sampler_preset_for("qwen3", "Qwen3 4B Instruct Awq", -1);
    assert(!strcmp(p->name, "qwen3"));
    assert(EQ(p->temp, 0.6f) && EQ(p->top_p, 0.95f) && p->top_k == 20);
    assert(EQ(p->min_p, 0.0f));

    p = sampler_preset_for("qwen2", "Qwen2.5 32B Instruct", -1);
    assert(!strcmp(p->name, "qwen2.5"));
    assert(EQ(p->temp, 0.7f) && EQ(p->top_p, 0.8f) && p->top_k == 20);
    assert(EQ(p->repeat_penalty, 1.05f));

    p = sampler_preset_for("gemma3", "Gemma 3 4b It", -1);
    assert(!strcmp(p->name, "gemma3"));
    assert(EQ(p->temp, 1.0f) && EQ(p->top_p, 0.95f) && p->top_k == 64);

    p = sampler_preset_for("phi3", "Phi 3.5 Mini Instruct", -1);
    assert(!strcmp(p->name, "phi3"));
    assert(EQ(p->temp, 0.0f));

    // The 2026-09-14 Windows report: Gemma 4 served under Gemma 3's preset
    // inherited a repeat penalty of 1.10 that no Gemma generation_config
    // carries, and every native tool call came out as special-token soup at
    // the family's own temperature. Google's generation_config.json for the
    // 12B, E4B, 26B-A4B and 31B instruction models all read temperature 1.0,
    // top_k 64, top_p 0.95 and no repetition_penalty (transformers' 1.0), so
    // that is the preset, keyed on the template family as well as the arch
    // so a forced --chat-template gemma4 lands on it too.
    p = sampler_preset_for("gemma4", "Gemma 4 12b It", -1);
    assert(!strcmp(p->name, "gemma4"));
    assert(EQ(p->temp, 1.0f) && EQ(p->top_p, 0.95f) && p->top_k == 64);
    assert(EQ(p->min_p, 0.0f) && EQ(p->repeat_penalty, 1.0f));
    assert(!strcmp(sampler_preset_for("llama", "anything", TMPL_GEMMA4)->name, "gemma4"));
    assert(!strcmp(sampler_preset_for("llama", "anything", TMPL_GEMMA4_MAINLINE)->name, "gemma4"));
    // Gemma 3's own generation_config.json (top_k 64, top_p 0.95, do_sample,
    // no temperature and no repetition_penalty keys) has no penalty either:
    // the 1.10 this preset carried was runner's calibration wearing the
    // Gemma team's citation.
    p = sampler_preset_for("gemma3", "Gemma 3 4b It", -1);
    assert(EQ(p->repeat_penalty, 1.0f));
    // Qwen 3.8: its generation_config.json and model card (thinking mode,
    // which is the runner's default for the family) say temperature 1.0,
    // top_p 0.95, top_k 20, min_p 0, repetition_penalty 1.0. The arch is
    // qwen35 and the name carries "qwen3", which used to land on Qwen3's
    // 0.6.
    p = sampler_preset_for("qwen35", "Qwen3.8 27B", TMPL_QWEN38);
    assert(!strcmp(p->name, "qwen38"));
    assert(EQ(p->temp, 1.0f) && EQ(p->top_p, 0.95f) && p->top_k == 20);
    assert(EQ(p->repeat_penalty, 1.0f) && EQ(p->min_p, 0.0f));
    // Qwen3-Coder-30B-A3B-Instruct generation_config.json: temperature 0.7,
    // top_p 0.8, top_k 20 (it is a qwen3moe file whose name also carries
    // "qwen3"). Its repetition_penalty 1.05 is not taken: measured 0 of 8
    // well-formed calls against 8 of 8 at 1.0 (sample.c).
    p = sampler_preset_for("qwen3moe", "Qwen3 Coder 30B A3B Instruct", TMPL_QWEN3_CODER);
    assert(!strcmp(p->name, "qwen3-coder"));
    assert(EQ(p->temp, 0.7f) && EQ(p->top_p, 0.8f) && p->top_k == 20);
    assert(EQ(p->repeat_penalty, 1.0f));
    // Granite 4.2 (3b and 8b generation_config.json): temperature 1.0,
    // top_p 0.95, do_sample, nothing else; it used to fall through to the
    // generic preset and its 1.10 penalty.
    p = sampler_preset_for("granitehybrid", "Granite 4.2 8b", TMPL_GRANITE42);
    assert(!strcmp(p->name, "granite42"));
    assert(EQ(p->temp, 1.0f) && EQ(p->top_p, 0.95f) && p->top_k == 0);
    assert(EQ(p->repeat_penalty, 1.0f) && EQ(p->min_p, 0.0f));
    // Muse-Glimmer-1.5's generation_config.json: temperature 1.0, top_p 0.95, top_k 64, and no min_p (the generic
    // preset's 0.05 was not the publisher's); Muse-Glimmer-30B, which publishes none, keeps the generic preset
    p = sampler_preset_for("muse-glimmer", "Muse Glimmer 1.5 30B", TMPL_MUSE15);
    assert(!strcmp(p->name, "muse15"));
    assert(EQ(p->temp, 1.0f) && EQ(p->top_p, 0.95f) && p->top_k == 64);
    assert(EQ(p->min_p, 0.0f) && EQ(p->repeat_penalty, 1.0f));
    assert(!strcmp(sampler_preset_for("muse-glimmer", "Muse Glimmer 30B", TMPL_MUSE)->name, "generic"));
    // Qwen3 proper keeps its own card: 0.6 / 0.95 / 20 (generation_config
    // of Qwen3-4B agrees), and a qwen3 file under the plain thinking ChatML
    // template stays there.
    assert(!strcmp(sampler_preset_for("qwen3", "Qwen3 4B", TMPL_CHATML_THINK)->name, "qwen3"));

    // three families share `general.architecture: llama`, so the name is the
    // only thing that separates them
    p = sampler_preset_for("llama", "Llama 3.2 3B Instruct", -1);
    assert(!strcmp(p->name, "llama3"));
    assert(EQ(p->temp, 0.6f) && EQ(p->top_p, 0.9f));
    assert(!strcmp(sampler_preset_for("llama", "Meta Llama 3.1 8B Instruct", -1)->name,
                   "llama3"));

    p = sampler_preset_for("llama", "Mistral-7B-Instruct-v0.3", -1);
    assert(!strcmp(p->name, "mistral"));
    assert(EQ(p->temp, 0.7f) && EQ(p->top_p, 1.0f));

    p = sampler_preset_for("llama", "Smollm2 1.7B 8k Mix7 Ep2 v2", -1);
    assert(!strcmp(p->name, "smollm2"));
    assert(EQ(p->temp, 0.2f) && EQ(p->top_p, 0.9f));

    // Mistral Nemo departs from the rest of the Mistral family: the vendor
    // card demands temperature 0.3. Plain Mistrals must NOT land here, and
    // NVIDIA's "Nemotron" (which contains "nemo") must not either.
    p = sampler_preset_for("llama", "Mistral-Nemo-Instruct-2407", -1);
    assert(!strcmp(p->name, "mistral-nemo"));
    assert(EQ(p->temp, 0.3f));
    assert(!strcmp(sampler_preset_for("llama", "Mistral-7B-Instruct-v0.3", -1)->name,
                   "mistral"));
    assert(strcmp(sampler_preset_for("llama", "Nemotron Mini 4B", -1)->name,
                  "mistral-nemo") != 0);

    // European llama-declaring families with published settings.
    p = sampler_preset_for("llama", "Lucie-7B-Instruct", -1);
    assert(!strcmp(p->name, "lucie"));
    assert(EQ(p->temp, 0.6f) && EQ(p->top_p, 0.9f));

    p = sampler_preset_for("llama", "salamandra-7b-instruct", -1);
    assert(!strcmp(p->name, "salamandra"));
    assert(EQ(p->temp, 0.6f) && EQ(p->repeat_penalty, 1.2f));

    p = sampler_preset_for("llama", "Teuken-7B-instruct-commercial-v0.4", -1);
    assert(!strcmp(p->name, "teuken"));
    assert(EQ(p->temp, 0.7f) && EQ(p->top_p, 0.95f));

    // EuroLLM publishes no sampling settings (gated repo, no guidance in the
    // quantizer mirrors) — it must stay on generic rather than borrow one.
    assert(!strcmp(sampler_preset_for("llama", "EuroLLM-9B-Instruct", -1)->name,
                   "generic"));

    // Quantizer metadata is unreliable: a real community salamandra GGUF
    // ships general.name "snapshots". The combined identity (name + load-path
    // basename) recovers the family; call sites resolve through it.
    char ident[256];
    sampler_ident("snapshots", "models/salamandra-7b-instruct-Q4_K_M-f32.gguf",
                  ident, sizeof(ident));
    p = sampler_preset_for("llama", ident, -1);
    assert(!strcmp(p->name, "salamandra"));
    sampler_ident(NULL, "C:\\models\\Mistral-Nemo-Instruct.gguf",
                  ident, sizeof(ident));
    assert(!strcmp(sampler_preset_for("llama", ident, -1)->name, "mistral-nemo"));

    // Gridcore Syntetik declares arch "llama", name "gridcore-<size>"; the
    // suite-native contract compiler resolves to a deterministic preset, not
    // a vendor one, and greedy is the point (temp 0, no penalty).
    p = sampler_preset_for("llama", "gridcore-10m", -1);
    assert(!strcmp(p->name, "gridcore"));
    assert(EQ(p->temp, 0.0f) && EQ(p->repeat_penalty, 1.0f) && p->top_k == 0);
    assert(!strcmp(sampler_preset_for("llama", "Syntetik 350M", -1)->name, "gridcore"));
}

// A model nobody published numbers for must not silently borrow another
// family's: it falls back to the generic preset, which is what runner shipped
// as its fixed defaults before presets existed.
static void test_preset_fallback(void) {
    const sampler_preset *g = sampler_preset_for("llama", "tinyllama_tinyllama-1.1b-chat-v1.0", -1);
    assert(!strcmp(g->name, "generic"));
    assert(EQ(g->temp, 0.8f) && EQ(g->top_p, 0.95f) && EQ(g->min_p, 0.05f));
    assert(g->top_k == 40 && EQ(g->repeat_penalty, 1.0f));   // 1.10 until 2026-09-15 (R4.12.7)

    // "tinyllama" must not be read as the llama-3 family
    assert(strcmp(sampler_preset_for("llama", "TinyLlama 1.1B", -1)->name, "llama3") != 0);
    // missing or unknown metadata is not an error
    assert(!strcmp(sampler_preset_for(NULL, NULL, -1)->name, "generic"));
    assert(!strcmp(sampler_preset_for("mamba", "", -1)->name, "generic"));
}

static void test_preset_table_is_enumerable(void) {
    int n = 0;
    for (const sampler_preset *p = sampler_preset_at(0); p; p = sampler_preset_at(++n)) {
        assert(p->name && p->name[0]);
        assert(p->source && p->source[0]);   // every preset states where it came from
        assert(p->temp >= 0.0f && p->top_p > 0.0f && p->repeat_penalty > 0.0f);
    }
    assert(n >= 8);
    assert(sampler_preset_at(n) == NULL);
}

static void test_override_precedence(void) {
    sampler s = { .rng = 12345 };
    sampler_override none = {0};

    const sampler_preset *p = sampler_resolve(&s, "qwen3", "Qwen3 4B", -1, &none);
    assert(!strcmp(p->name, "qwen3"));
    assert(EQ(s.temp, 0.6f) && EQ(s.top_p, 0.95f) && s.top_k == 20);
    assert(s.rng == 12345);  // resolution never disturbs sampler state

    // an explicit value always wins, and only that field moves
    sampler_override ov = { .has_temp = true, .temp = 0.05f,
                            .has_repeat_penalty = true, .repeat_penalty = 1.0f };
    p = sampler_resolve(&s, "qwen3", "Qwen3 4B", -1, &ov);
    assert(EQ(s.temp, 0.05f) && EQ(s.repeat_penalty, 1.0f));
    assert(EQ(s.top_p, 0.95f) && s.top_k == 20);

    // overrides win over the generic preset too, and a zero override is a
    // real value rather than "unset"
    sampler_override zero = { .has_top_k = true, .top_k = 0,
                              .has_min_p = true, .min_p = 0.0f };
    p = sampler_resolve(&s, "llama", "tinyllama", -1, &zero);
    assert(!strcmp(p->name, "generic"));
    assert(s.top_k == 0 && EQ(s.min_p, 0.0f) && EQ(s.temp, 0.8f));

    // resolving twice from the same overrides is idempotent — the server
    // re-resolves on every model swap
    sampler again = s;
    sampler_resolve(&s, "llama", "tinyllama", -1, &zero);
    assert(!memcmp(&again, &s, sizeof s));
}

static void test_describe(void) {
    sampler s = {0};
    sampler_override none = {0};
    const sampler_preset *p = sampler_resolve(&s, "gemma3", "Gemma 3 4b It", -1, &none);
    char buf[256];
    sampler_describe(&s, p, buf, sizeof buf);
    assert(strstr(buf, "gemma3"));
    assert(strstr(buf, "top_k 64"));
    assert(strstr(buf, "temp 1.00"));
    // a short buffer must truncate, not overrun
    char tiny[8];
    sampler_describe(&s, p, tiny, sizeof tiny);
    assert(strlen(tiny) < sizeof tiny);
}

// The contract: `temp <= 0` returns the model's argmax. The repeat penalty is
// a diversity knob and has no meaning when the caller asked for the single
// most likely token, so greedy decoding does not apply it. Before this, a
// repeated token could be pushed below its rivals and `--temp 0` returned
// something that was not the argmax at all.
static void test_greedy_ignores_repeat_penalty(void) {
    sampler s = { .temp = 0.0f, .repeat_penalty = 2.0f, .top_p = 1.0f };
    sampler_reset(&s);
    float logits[4] = { 10.0f, 9.0f, 1.0f, 0.5f };

    assert(sample_pick(&s, logits, 4, NULL, NULL) == 0);
    sampler_accept(&s, 0);   // token 0 is now in the penalty window
    float again[4] = { 10.0f, 9.0f, 1.0f, 0.5f };
    assert(sample_pick(&s, again, 4, NULL, NULL) == 0);
    // and the logits themselves are left untouched for the caller
    assert(EQ(again[0], 10.0f));
}

// ...but sampling still penalises. Same window, temp above zero: with the
// penalty halving token 0's logit it drops below token 1, and a temperature
// low enough to make sampling deterministic must therefore pick token 1.
static void test_sampling_applies_repeat_penalty(void) {
    sampler s = { .temp = 0.01f, .repeat_penalty = 2.0f, .top_p = 1.0f, .rng = 7 };
    sampler_reset(&s);
    sampler_accept(&s, 0);
    float logits[4] = { 10.0f, 9.0f, 1.0f, 0.5f };
    assert(sample_pick(&s, logits, 4, NULL, NULL) == 1);
}

// The penalty applies ONCE per distinct token in the window, however often
// it recurs there. That is the reference semantics: transformers'
// RepetitionPenaltyLogitsProcessor gathers each id's score and scatters one
// penalised value back (a repeated id is written twice with the same number),
// and llama.cpp's penalties sampler applies repeat_penalty once per distinct
// token and leaves counting to the frequency penalty. Applying it per
// occurrence compounds it: a token seen five times in the 256-token window
// was divided by penalty^5, so llama3's 1.10 preset cut its logit by 38%.
// Here 1.5 once leaves token 0 on top (10/1.5 = 6.67 > 6); compounded over
// three occurrences it fell to 2.96 and token 1 won.
static void test_repeat_penalty_applies_once_per_distinct_token(void) {
    sampler s = { .temp = 0.01f, .repeat_penalty = 1.5f, .top_p = 1.0f, .rng = 7 };
    sampler_reset(&s);
    sampler_accept(&s, 0);
    sampler_accept(&s, 0);
    sampler_accept(&s, 0);
    float logits[4] = { 10.0f, 6.0f, 1.0f, 0.5f };
    assert(sample_pick(&s, logits, 4, NULL, NULL) == 0);
    // and a negative logit is multiplied once, not cubed: -1 * 1.5 = -1.5
    // stays above token 2's -1.6, where -1 * 1.5^3 = -3.4 fell below it
    sampler t = { .temp = 0.01f, .repeat_penalty = 1.5f, .top_p = 1.0f, .rng = 7 };
    sampler_reset(&t);
    sampler_accept(&t, 1);
    sampler_accept(&t, 1);
    sampler_accept(&t, 1);
    float neg[3] = { -9.0f, -1.0f, -1.6f };
    assert(sample_pick(&t, neg, 3, NULL, NULL) == 1);
}

// Stop tokens are exempt from the penalty: a chat template puts the turn
// terminator in the prompt, so the penalty window is seeded with it and a
// penalised model can never end its turn.
static void test_stop_tokens_stay_exempt(void) {
    sampler s = { .temp = 0.01f, .repeat_penalty = 2.0f, .top_p = 1.0f, .rng = 7,
                  .no_penalty = { 0 }, .n_no_penalty = 1 };
    sampler_reset(&s);
    sampler_accept(&s, 0);
    float logits[4] = { 10.0f, 9.0f, 1.0f, 0.5f };
    assert(sample_pick(&s, logits, 4, NULL, NULL) == 0);
}

// The penalty window holds token ids, and nothing that fills it is bounded by
// the vocabulary the LOGITS were sized with: the tokenizer's n_vocab comes
// from tokenizer.ggml.tokens while the logits array is sized by tok_embd's
// rows, and speculative decoding accepts ids drafted from a second model's
// vocabulary. `logits[tok] /= repeat_penalty` is a read-modify-write, so an id
// outside [0, n_vocab) writes past the array — a scaled float at an index the
// model file chose. The padding either side of the logits is the canary.
static void test_penalty_window_ignores_ids_outside_the_vocabulary(void) {
    enum { PAD = 8, V = 4 };
    float *block = malloc(sizeof(float) * (PAD + V + PAD));
    assert(block);
    for (int i = 0; i < PAD + V + PAD; i++) block[i] = 100.0f + (float)i;
    float *logits = block + PAD;
    logits[0] = 10.0f; logits[1] = 9.0f; logits[2] = 1.0f; logits[3] = 0.5f;

    sampler s = { .temp = 0.01f, .repeat_penalty = 2.0f, .top_p = 1.0f, .rng = 7 };
    sampler_reset(&s);
    sampler_accept(&s, V + 3);   // past the end
    sampler_accept(&s, -2);      // and before the start
    assert(sample_pick(&s, logits, V, NULL, NULL) == 0);
    for (int i = 0; i < PAD; i++) assert(EQ(block[i], 100.0f + (float)i));
    for (int i = PAD + V; i < PAD + V + PAD; i++)
        assert(EQ(block[i], 100.0f + (float)i));
    free(block);
}

// Greedy with a validity filter stays greedy-over-valid-tokens, and still
// without the penalty.
static bool reject_zero(void *ud, int token) { (void)ud; return token != 0; }

static void test_greedy_constrained(void) {
    sampler s = { .temp = 0.0f, .repeat_penalty = 2.0f, .top_p = 1.0f };
    sampler_reset(&s);
    sampler_accept(&s, 1);
    float logits[4] = { 10.0f, 9.0f, 1.0f, 0.5f };
    assert(sample_pick(&s, logits, 4, reject_zero, NULL) == 1);
}

// The "no filter at all" configuration -- top-k off, top-p 1.0, min-p off --
// is now served from a head instead of a full-vocabulary sort, with the head
// sized from the roulette draw itself. Two properties have to survive that,
// and both are checked here through the public API only:
//
//   determinism -- the same seed and the same logits must give the same token,
//   because the head is sized from a draw and a bug there would show up as a
//   seed-dependent wobble;
//
//   distribution -- sampling many seeds must still track the softmax over the
//   WHOLE vocabulary. If the head were sized too small the tail would be
//   truncated and the common tokens would be over-represented.
//
// The stronger check that the token is bit-for-bit what the old full sort
// returned is an end-to-end one against the previous binary at a fixed seed;
// it is recorded in docs/ rather than run here, since it needs two builds.
static void test_no_filter_sampling_is_deterministic_and_unbiased(void) {
    enum { V = 8192, TRIALS = 4000 };
    float *logits = malloc(sizeof(float) * V);
    float *scratch = malloc(sizeof(float) * V);
    assert(logits && scratch);
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < V; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        logits[i] = (float)((seed >> 40) / (double)(1 << 24)) * 4.0f - 6.0f;
    }
    // three dominant tokens carrying most of the mass
    logits[42] = 6.0f; logits[1234] = 5.4f; logits[7000] = 4.8f;

    sampler base = {0};
    base.temp = 1.0f; base.top_p = 1.0f; base.top_k = 0; base.min_p = 0.0f;
    base.repeat_penalty = 1.0f;

    // determinism: same seed twice, same token
    for (int trial = 0; trial < 50; trial++) {
        sampler a = base, b = base;
        a.rng = b.rng = 0xD1CE0000ull + (uint64_t)trial;
        memcpy(scratch, logits, sizeof(float) * V);
        int ta = sample_pick(&a, scratch, V, NULL, NULL);
        memcpy(scratch, logits, sizeof(float) * V);
        int tb = sample_pick(&b, scratch, V, NULL, NULL);
        assert(ta == tb);
    }

    // distribution: empirical frequency of the dominant tokens must match the
    // analytic softmax over the whole vocabulary
    double mx = -1e30, total = 0;
    for (int i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    for (int i = 0; i < V; i++) total += exp(logits[i] - mx);
    const int watch[3] = { 42, 1234, 7000 };
    int hits[3] = {0, 0, 0};
    sampler s = base;
    s.rng = 0xBEEF1234ull;
    for (int trial = 0; trial < TRIALS; trial++) {
        memcpy(scratch, logits, sizeof(float) * V);
        int tok = sample_pick(&s, scratch, V, NULL, NULL);
        for (int w = 0; w < 3; w++) if (tok == watch[w]) hits[w]++;
    }
    for (int w = 0; w < 3; w++) {
        double want = exp(logits[watch[w]] - mx) / total;
        double got = (double)hits[w] / TRIALS;
        // 4000 draws: a 4-sigma band on the rarest of the three is ~0.02
        assert(fabs(got - want) < 0.03);
    }
    free(logits); free(scratch);
    puts("ok: no-filter sampling is deterministic and matches the full softmax");
}


// top-k runs by quickselect, whose comment promised a median-of-three pivot;
// the code parked the MINIMUM of the three instead. On input that is already
// in rank order -- every logit tied (ties rank by id), or logits that fall
// with the id -- each pass then peels one candidate, and selection costs
// n*k: 680 ms per token at top_k 2000 over a 262k vocabulary, 15 ms at 40,
// against ~1.5 ms for the same call on shuffled logits. The gate compares the
// two shapes on the same host (a ratio, so a slow runner scales both), and
// checks the pick is still inside the top k: all tied, the k survivors are
// ids 0..k-1.
static double cpu_ms(void) { return (double)clock() * 1000.0 / CLOCKS_PER_SEC; }

static void test_topk_selection_is_linear_on_ranked_input(void) {
    enum { V = 262144, K = 2000 };
    float *tied = malloc(sizeof(float) * V), *mixed = malloc(sizeof(float) * V);
    assert(tied && mixed);
    for (int i = 0; i < V; i++) {
        tied[i] = 0.0f;
        mixed[i] = (float)((i * 2654435761u) % 10007u) * 1e-3f;
    }
    sampler a = { .temp = 1.0f, .top_p = 1.0f, .top_k = K,
                  .repeat_penalty = 1.0f, .rng = 7 };
    sampler b = a;
    double t0 = cpu_ms();
    int tok = sample_pick(&a, tied, V, NULL, NULL);
    double t_tied = cpu_ms() - t0;
    t0 = cpu_ms();
    (void)sample_pick(&b, mixed, V, NULL, NULL);
    double t_mixed = cpu_ms() - t0;
    assert(tok >= 0 && tok < K);
    printf("ok: top-k on tied logits %.1f ms, shuffled %.1f ms\n", t_tied, t_mixed);
    assert(t_tied < 10.0 * t_mixed + 50.0);
    free(tied); free(mixed);
}

// The DETECTED TEMPLATE outranks the model name. Both answer "which family is
// this", but the template is read out of the checkpoint while the name is a
// label a re-quantiser can change -- and for Nemo the two presets disagree on
// the temperature its own model card calls out (0.3, not 0.7).
// A constrained pick ranks the vocabulary a prefix at a time instead of
// sorting all of it, and with top-k off it settles the pick from a prefix
// when the entries below cannot change it. Checked through the public API:
//
//   equivalence -- a filter that admits everything gives the unconstrained
//   pick under top-k (the same candidates reach the same arithmetic), and a
//   filter that refuses the best 300 gives the pick of a vocabulary where
//   those 300 were never likely, which forces the ranking past its first
//   prefix;
//
//   economy -- the filter is asked about top_k candidates, not about the
//   vocabulary, and with top-k off on a peaked distribution about one prefix.
//   This is the regression the change exists for: a filter call per
//   vocabulary entry on every sampled token of a tool call.
static int ok_calls;
static bool admit_all(void *ud, int token) { (void)ud; (void)token; ok_calls++; return true; }
static bool refuse_marked(void *ud, int token) {
    ok_calls++;
    return !((const unsigned char *)ud)[token];
}

static void peaked_logits(float *l, int n, unsigned seed) {
    // a few likely tokens over a long, low tail: the shape of a real step
    for (int i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        l[i] = -6.0f - 6.0f * (float)(seed >> 8) / 16777216.0f;
    }
    for (int j = 0; j < 12; j++) {
        seed = seed * 1664525u + 1013904223u;
        l[seed % (unsigned)n] = 6.0f - 0.7f * (float)j;
    }
}

static void test_constrained_pick_ranks_a_prefix(void) {
    enum { V = 50000 };
    float *base = malloc(sizeof(float) * V), *x = malloc(sizeof(float) * V);
    unsigned char *mark = calloc(V, 1);
    assert(base && x && mark);
    for (unsigned seed = 1; seed <= 40; seed++) {
        peaked_logits(base, V, seed);
        sampler a = { .temp = 0.8f, .top_p = 0.95f, .min_p = 0.05f,
                      .repeat_penalty = 1.0f, .top_k = 40, .rng = sampler_seed_state(seed) };
        sampler b = a;
        memcpy(x, base, sizeof(float) * V);
        int free_pick = sample_pick(&a, x, V, NULL, NULL);
        memcpy(x, base, sizeof(float) * V);
        ok_calls = 0;
        int all_pick = sample_pick(&b, x, V, admit_all, NULL);
        assert(all_pick == free_pick);
        assert(a.rng == b.rng);
        assert(ok_calls == 40);   // top_k candidates, not the vocabulary

        // top-k off: the likely tokens carry the mass, one prefix settles it
        sampler c = { .temp = 0.8f, .top_p = 0.9f, .repeat_penalty = 1.0f,
                      .rng = sampler_seed_state(seed) };
        memcpy(x, base, sizeof(float) * V);
        ok_calls = 0;
        int open_pick = sample_pick(&c, x, V, admit_all, NULL);
        assert(open_pick >= 0 && open_pick < V);
        assert(ok_calls <= 256);
    }

    // refuse the 300 best: the first prefix of 256 holds nothing valid
    peaked_logits(base, V, 77);
    for (int j = 0; j < 300; j++) {
        int best = 0;
        for (int i = 1; i < V; i++)
            if (!mark[i] && (mark[best] || base[i] > base[best])) best = i;
        mark[best] = 1;
    }
    for (unsigned seed = 1; seed <= 20; seed++) {
        sampler a = { .temp = 0.8f, .top_p = 0.95f, .repeat_penalty = 1.0f,
                      .top_k = 40, .rng = sampler_seed_state(seed) };
        sampler b = a;
        memcpy(x, base, sizeof(float) * V);
        int got = sample_pick(&a, x, V, refuse_marked, mark);
        for (int i = 0; i < V; i++) x[i] = mark[i] ? -1e30f : base[i];
        int want = sample_pick(&b, x, V, NULL, NULL);
        assert(got == want && !mark[got]);
        // greedy takes the best valid one
        sampler g = { .temp = 0.0f, .top_p = 1.0f, .repeat_penalty = 1.0f };
        memcpy(x, base, sizeof(float) * V);
        int first = sample_pick(&g, x, V, refuse_marked, mark);
        int best = -1;
        for (int i = 0; i < V; i++)
            if (!mark[i] && (best < 0 || base[i] > base[best])) best = i;
        assert(first == best);
    }
    free(base); free(x); free(mark);
}

// A sparse grammar state (an enum member, a key): fewer than top_k entries of
// the vocabulary are valid, so the ranking runs out of prefixes and the rest
// of the vocabulary is scanned once instead of sorted (R3.23). Valid entries
// sit both inside the sorted prefixes (ranks 300 to 2,000) and below them,
// and the pick must equal the one over a vocabulary where the invalid entries
// were never likely, with every entry asked about at most once: once with
// fewer valid entries than top_k, once with far more (the scan's ranking then
// decides which of them are the top_k).
static const float *rank_base;
static int by_logit_desc(const void *a, const void *b) {
    float x = rank_base[*(const int *)a], y = rank_base[*(const int *)b];
    return x < y ? 1 : x > y ? -1 : *(const int *)a - *(const int *)b;
}

static void test_sparse_filter_is_scanned_once(void) {
    enum { V = 50000 };
    float *base = malloc(sizeof(float) * V), *x = malloc(sizeof(float) * V);
    int *rank = malloc(sizeof(int) * V);
    unsigned char *refuse = malloc(V);
    assert(base && x && rank && refuse);
    peaked_logits(base, V, 91);
    for (int i = 0; i < V; i++) rank[i] = i;
    rank_base = base;
    qsort(rank, V, sizeof(int), by_logit_desc);   // rank[r] = id at rank r
    int picks[64] = {0};
    int settled[2] = {0, 0};   // picks made from the ranked prefix alone, per case
    for (int below = 20; below <= 1000; below += 980) {
        memset(refuse, 1, V);
        for (int j = 0; j < 5; j++) refuse[rank[300 + 337 * j]] = 0;       // inside the prefixes
        for (int j = 0; j < below; j++) refuse[rank[2048 + 7 + 47 * j]] = 0;   // only the scan finds these
        for (unsigned seed = 1; seed <= 30; seed++) {
            // the seed is mixed as every caller's is: a raw small state draws
            // near 0 and always takes the first candidate, where the order
            // below it would never be seen
            sampler a = { .temp = 0.8f, .top_p = 0.95f, .repeat_penalty = 1.0f,
                          .top_k = 40, .rng = sampler_seed_state(seed) };
            sampler b = a;
            memcpy(x, base, sizeof(float) * V);
            ok_calls = 0;
            int got = sample_pick(&a, x, V, refuse_marked, refuse);
            picks[got % 64]++;
            assert(ok_calls <= V);                    // no entry asked twice
            if (ok_calls <= 2048) settled[below > 20]++;
            for (int i = 0; i < V; i++) x[i] = refuse[i] ? -1e30f : base[i];
            int want = sample_pick(&b, x, V, NULL, NULL);
            assert(got == want && !refuse[got]);
            assert(a.rng == b.rng);
        }
    }
    int distinct = 0;
    for (int i = 0; i < 64; i++) distinct += picks[i] > 0;
    assert(distinct >= 10);   // the picks spread, so the order is exercised
    // R6.68.26: where the unexamined entries cannot change the pick, the
    // vocabulary is not scanned at all. Every pick above still equalled the
    // masked reference at the same draw, settled or not.
    // The two cases above hide every valid entry at rank 300 or lower, where a
    // model that follows its grammar never is: there the prefix carries too
    // little mass to settle anything, and the scan must run (their picks are
    // held to the reference either way). The state a schema reply spends most
    // of its tokens in is the one below: three valid entries among the model's
    // top ten, a handful far down. That pick must come from the prefix alone.
    int quick = 0;
    memset(refuse, 1, V);
    refuse[rank[0]] = refuse[rank[3]] = refuse[rank[7]] = 0;
    for (int j = 0; j < 6; j++) refuse[rank[5000 + 911 * j]] = 0;
    for (unsigned seed = 1; seed <= 60; seed++) {
        sampler a = { .temp = 0.8f, .top_p = 0.95f, .repeat_penalty = 1.0f,
                      .top_k = 40, .rng = sampler_seed_state(seed) };
        sampler b = a;
        memcpy(x, base, sizeof(float) * V);
        ok_calls = 0;
        int got = sample_pick(&a, x, V, refuse_marked, refuse);
        if (ok_calls <= 256) quick++;
        for (int i = 0; i < V; i++) x[i] = refuse[i] ? -1e30f : base[i];
        int want = sample_pick(&b, x, V, NULL, NULL);
        assert(got == want && !refuse[got]);
        assert(a.rng == b.rng);
    }
    assert(quick >= 57);   // 95%: a draw at the very edge may still need the scan
    free(base); free(x); free(rank); free(refuse);
    printf("ok: a sparse filter's pick is unchanged and each entry is asked once "
           "(%d distinct pick buckets; hidden-valid cases settled %d and %d of 30 "
           "without a scan; the top-ranked-valid case %d of 60 from 256 checks)\n",
           distinct, settled[0], settled[1], quick);
}

// sample_argmax against the index-tracking loop it replaces, on finite input:
// ties (the first wins), the mask value -1e30 the constrained paths write, one
// entry, and random vectors with many ties at lengths around a vector width.
// A NaN is not tested: both loops are built with fast math, under which a
// comparison against NaN may go either way, so neither has an answer to hold.
static int tracking_argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

static void test_argmax_is_the_tracking_loop(void) {
    float a[8] = { 1, 5, 5, 2, 5, -1, 0, 3 };
    assert(sample_argmax(a, 8) == 1);
    float e[6] = { -1e30f, -1e30f, 3, 1e30f, 1e30f, -1e30f };
    assert(sample_argmax(e, 6) == 3);
    float g[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    assert(sample_argmax(g, 4) == 0);
    float f[1] = { -2 };
    assert(sample_argmax(f, 1) == 0);
    unsigned s = 12345;
    for (int n = 1; n <= 70; n++) {
        float v[70];
        for (int rep = 0; rep < 50; rep++) {
            for (int i = 0; i < n; i++) {
                s = s * 1103515245u + 12345u;
                v[i] = (float)((s >> 16) % 17) - 8.0f;    // few values: many ties
            }
            assert(sample_argmax(v, n) == tracking_argmax(v, n));
        }
    }
    printf("ok: sample_argmax equals the index-tracking loop on finite input, ties included\n");

    // Bit-safe NaN policy across all 16 pointer alignments mod 64 bytes (0, 4, ..., 60):
    // leading NaN returns 0; interior NaNs are ignored across SIMD lanes without lane poisoning.
    void *raw_al = malloc(sizeof(float) * 288 + 64u);
    assert(raw_al != NULL);
    float *al_base = (float *)(((uintptr_t)raw_al + 63u) & ~(uintptr_t)63u);
    // Inject the quiet NaN as bytes because fast-math forbids the NAN macro.
    const uint32_t qnan = 0x7fc00000u;
    for (int off = 0; off < 16; off++) {
        float *p = al_base + off;
        for (int i = 0; i < 257; i++) p[i] = -50.0f - (float)(i % 19);
        memcpy(&p[0], &qnan, sizeof qnan);
        p[193] = 42.0f;
        assert(sample_argmax(p, 257) == 0);

        for (int i = 0; i < 257; i++) p[i] = -50.0f - (float)(i % 19);
        p[3] = 12.5f;
        memcpy(&p[19], &qnan, sizeof qnan); // same 16-lane ZMM slot as p[3]
        p[35] = -5.0f;
        p[200] = 11.0f;
        assert(sample_argmax(p, 257) == 3);

        for (int i = 0; i < 257; i++) p[i] = -100.0f;
        memcpy(&p[7], &qnan, sizeof qnan);
        p[180] = -2.25f;
        assert(sample_argmax(p, 257) == 180);
    }
    free(raw_al);
    printf("ok: sample_argmax bit-safe leading and interior NaN invariance across all 16 alignments mod 64\n");
}

// Greedy returns the FIRST index holding the greatest logit, as the single
// index-tracking loop it replaced did.
static void test_greedy_takes_the_first_of_equal_maxima(void) {
    enum { V = 5000 };
    float *l = malloc(sizeof(float) * V);
    assert(l);
    for (int i = 0; i < V; i++) l[i] = -1.0f - (float)(i % 7);
    l[1234] = 3.5f; l[4321] = 3.5f; l[77] = 3.25f;
    sampler s = { .temp = 0.0f, .top_p = 1.0f, .repeat_penalty = 1.0f };
    assert(sample_pick(&s, l, V, NULL, NULL) == 1234);
    free(l);
}

static void test_template_outranks_the_model_name(void) {
    // a Nemo export whose name says nothing about Nemo, or nothing about
    // Mistral: by name alone both land on the wrong preset
    assert(!strcmp(sampler_preset_for("llama", "MN-12B-Instruct", -1)->name,
                   "llama3") ||
           strcmp(sampler_preset_for("llama", "MN-12B-Instruct", -1)->name,
                  "mistral-nemo") != 0);
    assert(!strcmp(sampler_preset_for("llama", "Mistral-12B-Instruct", -1)->name,
                   "mistral"));
    // with the template known, both reach mistral-nemo
    assert(!strcmp(sampler_preset_for("llama", "MN-12B-Instruct",
                                      TMPL_MISTRAL_NEMO)->name, "mistral-nemo"));
    assert(!strcmp(sampler_preset_for("llama", "Mistral-12B-Instruct",
                                      TMPL_MISTRAL_NEMO)->name, "mistral-nemo"));
    // and the v0.1/v0.2 and v0.3 framings both mean the plain preset
    assert(!strcmp(sampler_preset_for("llama", "whatever",
                                      TMPL_MISTRAL)->name, "mistral"));
    assert(!strcmp(sampler_preset_for("llama", "whatever",
                                      TMPL_MISTRAL_V1)->name, "mistral"));
    // a suite-native model still wins over the template: it is checked first
    // and its name is the only thing that identifies it
    assert(!strcmp(sampler_preset_for("llama", "gridcore-10m",
                                      TMPL_MISTRAL_NEMO)->name, "gridcore"));
    // an unknown template does not disturb name-based selection
    assert(!strcmp(sampler_preset_for("llama", "Mistral-Nemo-Instruct-2407",
                                      -1)->name, "mistral-nemo"));
}

// A NaN logit (a poisoned upstream activation) ranks below every real value,
// so a top-k pick never draws it and the comparator stays a total order.
// The ranking rests on an isnan() that -ffast-math let clang 22 fold to 0,
// which turned the NaN handling back into an inconsistent comparator; the
// NaNs sit inside the first k entries, where the heap starts, so that ranking
// is what decides. The NaN is made at run time, out of reach of the folder.
static void test_nan_logits_rank_last(void) {
    volatile float zero = 0.0f;
    const float nan = zero / zero;
    enum { N = 64, K = 4 };
    for (uint64_t seed = 1; seed <= 40; seed++) {
        float logits[N];
        for (int i = 0; i < N; i++) logits[i] = (float)((i * 37) % 17) * 0.25f;
        logits[0] = nan; logits[2] = nan; logits[N - 1] = nan;
        sampler s = { .temp = 1.0f, .top_k = K, .top_p = 1.0f, .rng = seed };
        sampler_reset(&s);
        int t = sample_pick(&s, logits, N, NULL, NULL);
        assert(t >= 0 && t < N && t != 0 && t != 2 && t != N - 1);
        // and among the finite logits it is one of the K best
        int better = 0;
        for (int i = 0; i < N; i++)
            if (i != 0 && i != 2 && i != N - 1 && logits[i] > logits[t]) better++;
        assert(better < K);
    }
}

// A caller's seed becomes the sampler's starting state through splitmix64.
// The seed used to be installed raw as the xorshift64 state, and xorshift's
// first output from a small state is small: rng_f32's first draw was exactly
// 0.0 for every seed up to about a thousand, so the roulette walk took the
// most likely candidate and the first sampled token of every request seeded
// 1, 2, 3, ... was the argmax (Qwen3-4B continuing `"E`, AT at 0.86 against
// the close at 0.14: AT 200 times in 200 under seeds 1000-1199).
static void test_seed_is_mixed_before_it_seeds_the_sampler(void) {
    // the published splitmix64 outputs for states 0 and 1 (Vigna's
    // splitmix64.c): the absolute anchor
    assert(sampler_seed_state(0) == 0xE220A8397B1DCDAFull);
    assert(sampler_seed_state(1) == 0x910A2DEC89025CC1ull);
    assert(sampler_seed_state(1000) == 0x3C1EBA8B4DCCC148ull);

    // the first pick over ten equally likely tokens, seeds 1 to 1000: each
    // bucket holds about 100 (sd 9.5); the raw seeds put all 1000 in bucket 0
    enum { K = 10, N = 1000 };
    int bucket[K] = {0};
    for (int i = 1; i <= N; i++) {
        float l[K];
        for (int j = 0; j < K; j++) l[j] = 0.0f;
        sampler s = { .temp = 1.0f, .top_p = 1.0f, .repeat_penalty = 1.0f,
                      .rng = sampler_seed_state((uint64_t)i) };
        int t = sample_pick(&s, l, K, NULL, NULL);
        assert(t >= 0 && t < K);
        bucket[t]++;
    }
    for (int j = 0; j < K; j++) assert(bucket[j] >= 60 && bucket[j] <= 140);

    // the branch the report measured: 0.86 against 0.14, sampled once per
    // seed 1..200. Both outcomes appear, the minority about 28 times (sd 4.9)
    int minority = 0;
    for (int i = 1; i <= 200; i++) {
        float l[2] = { logf(0.86f), logf(0.14f) };
        sampler s = { .temp = 1.0f, .top_p = 1.0f, .repeat_penalty = 1.0f,
                      .rng = sampler_seed_state((uint64_t)i) };
        minority += sample_pick(&s, l, 2, NULL, NULL) == 1;
    }
    assert(minority >= 10 && minority <= 50);
    printf("ok: seeds are mixed (first picks %d..%d per bucket, minority %d/200)\n",
           bucket[0], bucket[K - 1], minority);
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    test_nan_logits_rank_last();
    test_template_outranks_the_model_name();
    test_preset_selection();
    test_preset_fallback();
    test_preset_table_is_enumerable();
    test_override_precedence();
    test_describe();
    test_greedy_ignores_repeat_penalty();
    test_sampling_applies_repeat_penalty();
    test_repeat_penalty_applies_once_per_distinct_token();
    test_stop_tokens_stay_exempt();
    test_penalty_window_ignores_ids_outside_the_vocabulary();
    test_greedy_constrained();
    test_no_filter_sampling_is_deterministic_and_unbiased();
    test_topk_selection_is_linear_on_ranked_input();
    test_constrained_pick_ranks_a_prefix();
    test_sparse_filter_is_scanned_once();
    test_greedy_takes_the_first_of_equal_maxima();
    test_argmax_is_the_tracking_loop();
    test_seed_is_mixed_before_it_seeds_the_sampler();
    puts("sampler tests ok");
    return 0;
}
