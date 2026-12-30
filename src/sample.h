// Token sampling and the per-family sampling presets.
#ifndef RUNNER_SAMPLE_H
#define RUNNER_SAMPLE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef struct {
    float temp, top_p, min_p, repeat_penalty;
    int top_k;
    // Apply min_p relative to the raw (pre-temperature, pre-top_p) top-token
    // mass before temperature scaling and renormalization (Mistral 5 / NemoChonk
    // calibration: min_p = 0.005 prior to temperature scaling/renormalization).
    bool min_p_before_temp;
    uint64_t rng;
    int32_t recent[256];
    int n_recent, recent_head;
    // Ids exempt from the repeat penalty. A chat template puts its own turn
    // terminator in the prompt, and the prompt seeds the penalty window, so
    // penalising terminators can stop a model ever ending its turn. Holds the
    // whole stop set (engine.c asserts it against TOK_STOP_MAX).
    int32_t no_penalty[64];
    int n_no_penalty;
    // Scripted reply, a test hook. While `script` is set, sample_pick returns
    // the scripted ids in order instead of sampling, then -1 (a clean stop)
    // once they are spent. A fixture model knows nothing, so a protocol test
    // that needs the model to have SAID something specific -- a native tool
    // call in the family's own syntax, a call split at an awkward token
    // boundary -- scripts the reply and exercises every layer between the
    // sampler and the wire on known bytes. Installed per request by the
    // server under RUNNER_TEST_SCRIPTED_REPLY (completion.c), never by a
    // preset; a constraint still refuses a scripted id it would not admit.
    const int32_t *script;
    int script_n, script_at;
    // With the script: once it is spent, report an allocation failure (-2)
    // instead of a clean stop, so a protocol test reaches the generation-
    // fault path (`runner_test_fault`, the same gate) after the headers of a
    // streamed reply have gone out.
    bool script_fault;
    // A reweighting of the filtered candidates just before the draw, or NULL:
    // the tournament watermark (watermark.h, R1.8.1), installed per pick by
    // the engine's hook so this file never links it. It receives the
    // candidates' ids and probabilities (summing to 1) and rewrites the
    // probabilities in place; false is an allocation failure. Greedy decoding
    // never reaches it.
    bool (*reweight)(void *ud, const int32_t *ids, float *p, int n);
    void *reweight_ud;
} sampler;

// validity filter for constrained sampling; return true if token is allowed
typedef bool (*sample_ok_fn)(void *ud, int token);

void sampler_reset(sampler *s);
// The sampler state a caller's seed starts from: the first splitmix64 output
// for that seed, never 0 (the xorshift64's fixed point). Every seed a caller
// chooses -- a request's `seed`, `-s`, a fork seed -- goes through here, and
// so does the server's per-request stream (server_request_stream). Installed
// raw, a small seed was a small state, and xorshift's first draw from it was
// 0.0: the first sampled token of every request seeded 1, 2, 3, ... was the
// most likely one. A recorded state (a receipt's, a session image's) is
// already a state and is installed as it is.
uint64_t sampler_seed_state(uint64_t seed);
void sampler_accept(sampler *s, int tok);
// Pick next token; ok==NULL means unconstrained; returns -1 if no token allowed.
//
// Contract: temp <= 0 returns the model's argmax (the first *valid* token in
// argmax order when constrained). The repeat penalty is a diversity knob and
// is not applied there — greedy decoding is a determinism request, and a
// caller who wants the most likely token does not want a different one back.
// Returns the chosen token id, -1 when no candidate is valid (a clean stop),
// or -2 on an allocation failure (the caller must treat this as an error, not
// a stop).
int  sample_pick(sampler *s, float *logits, int n_vocab, sample_ok_fn ok, void *ud);
// Sample from a pre-sorted descending Top-K (k <= 64) device readout where
// scaled_p[i] = logit[ids[i]] / temp in cand_cmp order.
int  sample_pick_from_topk(sampler *s, const float *scaled_p, const int32_t *ids, int k);
// The first index holding the greatest value: what the loop
// `best = 0; for (i = 1..n) if (x[i] > x[best]) best = i;` returns on finite
// input, in two passes a compiler vectorises (that loop is not: it carries
// the index). Greedy picks and the speculative drafts share it. With a NaN in
// x the answer is unspecified, as it was for both loops: this unit is built
// with fast math, which lets a comparison against NaN go either way.
int  sample_argmax(const float *x, int n);
int  sample_second_argmax(const float *x, int n, int exclude_id);
// SpecInfer sequential residual rejection over ordered speculative tree children
// (returns the chosen token id and sets *matched_child to [0..n_children-1] on
// child acceptance or -1 on bonus/rejection).
int  sample_pick_tree_from_topk(sampler *s, const float *scaled_p, const int32_t *ids, int k,
                                const int32_t *child_toks, int n_children, int *matched_child);
int  sample_pick_tree(sampler *s, float *logits, int n_vocab, sample_ok_fn ok, void *ud,
                      const int32_t *child_toks, int n_children, int *matched_child);

// -------------------------------------------------- per-family sampling presets
//
// Model families publish recommended sampling settings and they differ a lot
// (Gemma 3 wants temp 1.0, SmolLM2 wants 0.2). One fixed set of defaults is
// wrong for most models, so runner picks a preset from the GGUF's
// `general.architecture` and `general.name`. Presets are visible rather than
// magic: logged at load, listed by --caps, reported by /v1/capabilities.

typedef struct {
    const char *name;    // preset id ("qwen3", "llama3", ..., "generic")
    const char *source;  // provenance of these numbers, printed by --caps
    float temp, top_p, min_p, repeat_penalty;
    int   top_k;
} sampler_preset;

// Values the caller set explicitly on the CLI. An explicit value always beats
// the preset, including an explicit zero.
typedef struct {
    bool  has_temp, has_top_p, has_min_p, has_top_k, has_repeat_penalty;
    float temp, top_p, min_p, repeat_penalty;
    int   top_k;
} sampler_override;

// The publisher's sampling defaults as the GGUF carries them
// (`general.sampling.temp`, `.top_p`, `.top_k`, `.min_p`: the converter copies
// them from the publisher's generation_config.json). They sit between the
// family preset and the CLI: request > CLI > file > preset (R4.12.6, owner
// 2026-10-02). The file's `penalty_repeat` is deliberately NOT read: a
// publisher's repetition_penalty measured as corrupting tool protocols in this
// sampler (Qwen3-Coder's 1.05, 0 of 8 calls well-formed against 8 of 8 at
// 1.0), and the presets document their penalty as calibration.
typedef struct {
    bool  has_temp, has_top_p, has_min_p, has_top_k;
    float temp, top_p, min_p;
    int   top_k;
} sampler_file;

// Preset for a model. Never NULL: an unrecognised model gets "generic".
// Either string may be NULL.
// `tmpl` is the DETECTED chat template (TMPL_* from template.h), or -1 when
// unknown. It wins over the model name where the two disagree, because the
// template is read from the checkpoint while the name is a label that can be
// changed by a re-quantiser: a Mistral-Nemo export renamed without "nemo" in
// it detected as Nemo by template and as plain Mistral by name, and the two
// presets differ on the temperature Nemo's own model card calls out.
const sampler_preset *sampler_preset_for(const char *arch, const char *name,
                                         int tmpl);
// combined matching identity: general.name + the load path's basename
// (quantizer metadata is unreliable; the filename carries the family name)
void sampler_ident(const char *name, const char *path, char *buf, size_t n);
// Enumerate the preset table; NULL past the end.
const sampler_preset *sampler_preset_at(int i);
// Apply preset then overrides to s. Touches only the five sampling knobs —
// rng state and the penalty window are left alone, a scripted reply is
// cleared — and returns the preset used, so callers can report it.
const sampler_preset *sampler_resolve(sampler *s, const char *arch,
                                      const char *name, int tmpl,
                                      const sampler_override *ov);
// The same with the file's defaults applied between preset and overrides;
// `file` may be NULL.
const sampler_preset *sampler_resolve_file(sampler *s, const char *arch,
                                           const char *name, int tmpl,
                                           const sampler_file *file,
                                           const sampler_override *ov);
// "sampling: from the file (general.sampling.*): temp 1.00, top_k 64" for the
// load banner, or "" when the file carries none of the four keys.
void sampler_file_describe(const sampler_file *f, char *buf, size_t cap);
// One-line human summary, e.g.
// "gemma3 (temp 1.00, top_p 0.95, top_k 64, min_p 0.00, repeat_penalty 1.10)"
void sampler_describe(const sampler *s, const sampler_preset *p,
                      char *buf, size_t cap);

#endif // RUNNER_SAMPLE_H
