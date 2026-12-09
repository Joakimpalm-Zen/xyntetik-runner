#ifndef RUNNER_ENVELOPE_H
#define RUNNER_ENVELOPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// Measured-envelope manifest reader (slice 2 of the certified-envelope gate).
//
// scripts/certify-envelope.py emits a `<model>.envelope.json` sidecar that
// INDEXES the evidence a certification run produced for one artifact. This
// reads the sidecar sitting next to a loaded model and reports whether the
// CURRENT runtime (version + compiled backend) matches what was measured.
// envelope_report is READ + REPORT ONLY; envelope_gate (slice 3) adds the
// load-time refusal for a matching outside-envelope verdict. Reporting never
// fails a load: an absent or malformed manifest is a state, not an error.
//
// Resolution is EXACT-MATCH by design (no closest-class fallback): the manifest
// only speaks for the runtime version and backend it was measured on. H8/H10
// wording — a configuration "matches a measured envelope", it is not "certified"
// as a standing property.

// The five states are distinguished by EPISTEMIC status, not just behavior: two
// of them (experimental, indeterminate) both load-with-a-banner but mean
// different things, and conflating them re-imports a semantic mismatch. What we
// KNOW about the model, from most to least:
enum envelope_state {
    ENV_UNCLASSIFIED = 0, // no manifest beside the model. TRANSITIONAL / LEGACY:
                       // the model predates or sits outside the certification
                       // pipeline, so there is nothing measured to say — NOT a
                       // measurement that came back inconclusive. Silent.
    ENV_CERTIFIED,     // manifest matches this version+backend and passed the gate
    ENV_OUTSIDE,       // manifest matches this version+backend, verdict outside-envelope
    ENV_EXPERIMENTAL,  // manifest MATCHES this version+backend and its verdict is
                       // literally "experimental" — a real measurement that came
                       // back inconclusive. Loads with a banner.
    ENV_INDETERMINATE, // a sidecar IS present but cannot be used to judge this
                       // run: unreadable/malformed, an unknown schema, or
                       // measured on a DIFFERENT version/backend ("foreign").
                       // We could not tell — distinct from "we measured and it
                       // was inconclusive". Fail-open: loads with a banner.
};

// `model_path`: the loaded GGUF path (the manifest is `<model_path>.envelope.json`).
// `runtime_version`: RUNNER_VERSION. `backend`: the compiled backend name
// ("metal" / "cuda" / "cpu"). Writes a one-line human summary into `out`
// (<= cap, always NUL-terminated when cap > 0) and returns the state.
// sha256 of a whole file as lowercase hex (exported for the training
// provenance record; the envelope gate uses it internally)
bool envelope_file_sha256(const char *path, char hex[65]);
// For a verifier that follows someone else's word (a lineage record, a bundle
// or pack manifest): the files it reads and hashes are named by a file that
// may be anyone's, and only a regular file is one of them. A record that
// cited /dev/zero, or a bundle whose listed file was a link to it, was hashed
// with no end; a FIFO would have held the open (R6.68.56, R6.68.63).
// record_regular_file says whether `path` is one; envelope_cited_sha256 is
// envelope_file_sha256 for such a path, false for anything else.
bool record_regular_file(const char *path);
bool record_regular_file_nofollow(const char *path);
bool envelope_cited_sha256(const char *path, char hex[65]);
bool envelope_cited_regular_sha256(const char *path, char hex[65]);
// sha256 of an in-memory buffer as lowercase hex (the transcript chain hash)
void envelope_data_sha256(const void *data, size_t n, char hex[65]);
// the same digest as raw bytes (signature inputs)
void envelope_data_sha256_raw(const void *data, size_t n, uint8_t out[32]);
// The value of one hex digit, either case, or -1: the decoder for every hex
// spelling this program reads back (digests, keys, signatures, %XX escapes).
static inline int hex_digit_value(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Strict 64-hex validator for every sha256 string read from a record or sidecar.
bool envelope_is_sha256_hex(const char *s);
// Single shared terminal-safe printer for any string from a record, data file
// or caller-supplied path (R6.94, R10.34): every byte outside printable ASCII
// (0x20..0x7e) prints as %XX (two uppercase hex digits), '%' itself as %25,
// every other byte as typed, a backslash included, so a Windows path reads as
// typed. The output is printable ASCII only, and two inputs never print the
// same (tests/test_envelope.c, test_safe_escape). max_chars counts input bytes; each is
// written whole, so a cut never ends inside an escape.
void envelope_print_safe(FILE *out, const char *s, size_t max_chars,
                         const char *fallback, bool ellipsis);
// The same escaping into a buffer, truncated at a whole escape to fit cap (no
// trailing '%' or '%X'); dst is always terminated when cap > 0. The result is
// for people to read: no caller uses it as a format string, parses it back or
// opens it as a path.
void envelope_copy_safe(char *dst, size_t cap, const char *s, const char *fallback);

// ---- notarized inference D1: xyntetik.runner.transcript.v2 ----------------
// The record that makes one inference a REPLAYABLE COMPUTATION: everything a
// verifier needs to rerun (model sha, build identity, profile, config, seed,
// prompt) plus what was produced (token ids, text, finish reason), bound by a
// chain hash. Verdict tiers are frozen from the D0 falsifier ladder: T1
// same-binary = bit-exact replay; T2 cross-ISA = token replay (libm is the
// bit blocker). The chain hash covers every byte of the file BEFORE the
// `,"chain"` key — recomputable by any reader with a text editor and
// sha256sum, which is the point. v2 (R1.17/R1.18) names the model, the
// adapter and their step records by base name and sha256, never by host
// path (a receipt is evidence a user may post), adds the model's -hf source,
// and carries profile.route; readers accept v1, whose objects hold "path".
#define TRANSCRIPT_SCHEMA    "xyntetik.runner.transcript.v2"
#define TRANSCRIPT_SCHEMA_V1 "xyntetik.runner.transcript.v1"
typedef struct {
    const char *out_path;
    const char *runner_version;
    const char *executable_path;   // OS-resolved running image, hashed
    const char *compiler, *os, *arch;
    // build flavor, or NULL for the default build: "t3" for the portable
    // bit-exact configuration (make T3=1); written as build.flavor only when set
    const char *build_flavor;
    const char *device;            // "cpu" | gpu device name
    bool        gpu;
    int         threads, n_ctx, n_batch, gpu_layers;
    int         gpu_window;        // CUDA prompt window; written when > 0
    const char *gpu_route;         // CUDA arithmetic routes (gpu.h); written when set
    bool        kv_q8;
    bool        kv_fp4;
    bool        kv_split;
    bool        kv_f32;           // --kv f32 (R6.32)
    const char *model_path;        // hashed; written as its base name
    // profile.route (model_route_receipt_json): backend, cpu_act and
    // backend_detail, which --verify checks on replay. NULL writes none.
    const char *route_json;
    const char *adapter_path;      // NULL = no adapter; hashed, base name
    float       adapter_scale;
    uint64_t    seed;
    float       temp, top_p, min_p, repeat_penalty;
    int         top_k, n_predict;
    bool        bos;
    const char *prompt_text;
    const int32_t *prompt_tokens;
    int         n_prompt;
    const char *output_text;       // the streamed bytes, verbatim
    size_t      output_text_len;
    const int32_t *output_tokens;
    int         n_output;
    bool        hit_stop;          // true = "stop", false = "length"
    // Receipt chain and signature (both optional). prev_hash is the
    // previous receipt's chain hash (64 hex) or NULL for a chain head;
    // sign_key_path names an xyntetik.runner.signkey.v1 file whose Ed25519
    // key signs every byte before the `,"signature"` key; model_sig_json is
    // the load-time model-signature verdict object (oms_result_json) or NULL.
    const char *prev_hash;
    const char *sign_key_path;
    const char *model_sig_json;
    // the adapter's load-time OMS verdict object (R1.2.3), or NULL: written
    // as a top-level "adapter_signature" (never a nested "signature" key,
    // which a signed record reserves for its own)
    const char *adapter_sig_json;
    // Speculation accounting: spec_source names the draft source the run was
    // configured with ("model" | "mtp" | "lookup") or NULL for plain
    // decoding, in which case no "speculation" object is written and the
    // record is byte-for-byte what it was. The walk is target-exact, but its
    // route is not plain decoding's (on CUDA the head's walk takes no decode
    // graph), so --verify binds the source the record names ("mtp" and
    // "lookup"; "model" needs --draft PATH). spec_default writes
    // "default":true when the workload default chose it (R3.39.4).
    const char *spec_source;
    bool        spec_default;
    int         spec_rounds, spec_drafted, spec_accepted;
    int         spec_lk_drafted, spec_lk_accepted;   // the lookup's share
    // Serve-mode receipts (R1.2.2). Precomputed digests (64 hex) skip the
    // per-record hashing of a multi-GB model and of the executable; NULL
    // hashes the files as the CLI always has. template_name replaces "raw"
    // in config.template (the prompt tokens are what a replay feeds either
    // way). serve_json, when set, is a JSON object written as "serve". The
    // record's chain hash is copied to chain_out (65 bytes) when non-NULL.
    const char *model_sha256, *binary_sha256;
    const char *template_name;
    const char *serve_json;
    char       *chain_out;
    // Agent transcripts, D4a (R1.1.2). constraints_json: a JSON array of
    // {"kind":..} objects naming what shaped the output beyond the sampler
    // (a grammar, a stop sequence, a scripted reply), written as
    // "constraints"; --verify refuses a record whose constraints it cannot
    // reproduce. tool_calls_json: a JSON array of {"name","arguments"}, the
    // calls the turn delivered, written as "tool_calls". NULL writes neither,
    // so an unconstrained record is what it always was.
    const char *constraints_json;
    const char *tool_calls_json;
    // R17.7: a JSON array of the tool results the request carried, each the
    // tool's text with its JSON parse and the call it answers, written as
    // "tool_results" (completion.c prior_results_json). NULL writes nothing.
    const char *tool_results_json;
    // R1.8.2: the watermark the sampler applied ({"scheme","key_id",
    // "layers","context","marked_tokens"}), written as "watermark"; a replay
    // needs the same key. NULL for an unmarked run.
    const char *watermark_json;
    // D6 (R1.1.5): the measured-envelope verdict this model loaded under, an
    // enum envelope_state, written as "envelope" in the manifest's own
    // vocabulary with the sha256 of the sidecar it came from. A record and
    // the manifest beside its model then name the same verdict in the same
    // words, and a reader can tell which manifest that was. The field is
    // written whenever the writer knows the state (envelope_known).
    bool        envelope_known;
    int         envelope_state;
} transcript_info;

// Where the file at `path` came from ("hf:<owner>/<repo>@<rev>", the -hf
// fetch), written as model.source by every receipt that names that file.
void transcript_model_source(const char *path, const char *source);

// Readers of either version: receipt_schema_ok accepts v2 and v1;
// receipt_file_name gives a model, adapter or record object's file name (v2
// "name", or the base of a v1 "path"), "" when it holds neither.
struct jv;
bool receipt_schema_ok(const char *schema_version);
const char *receipt_file_name(struct jv *obj);

// Signing keys: xyntetik.runner.signkey.v1, a 32-byte seed and the public
// key it derives as hex in a JSON object, with an "algo" of "ed25519" (RFC
// 8032, 32-byte key, 64-byte signature) or "ml-dsa-44" (FIPS 204, 1312-byte
// key, 2420-byte signature, quantum-resistant; keys derive deterministically
// from the seed and signing is deterministic, so a receipt re-signed with the
// same key is byte-identical). signkey_write generates from `seed` (32 random
// bytes the caller drew) and prints nothing; signkey_load parses one.
#define SIGN_ALGO_ED25519 "ed25519"
#define SIGN_ALGO_MLDSA44 "ml-dsa-44"
#define SIGN_PK_MAX  1312
#define SIGN_SK_MAX  2560
#define SIGN_SIG_MAX 2420
#define SIGN_PUBHEX_CAP (2 * SIGN_PK_MAX + 1)   // hex of the largest public key
typedef struct {
    const char *algo;               // one of the SIGN_ALGO_* literals
    size_t pk_n, sk_n, sig_n;
    uint8_t pk[SIGN_PK_MAX];
    uint8_t sk[SIGN_SK_MAX];
} signkey;
bool sign_algo_known(const char *algo);
// It never replaces a file: `path` must not exist, and *exists (when given)
// says that this was why it failed.
bool signkey_write(const char *path, const char *algo, const uint8_t seed[32],
                   char pub_hex[SIGN_PUBHEX_CAP], bool *exists);
bool signkey_load(const char *path, signkey *k);
// sig must hold k->sig_n bytes
bool signkey_sign(const signkey *k, uint8_t *sig, const void *m, size_t n);
// Verify the signature object of a receipt: `rec` is the whole file, the
// signed bytes are everything before the last `,"signature"`; the object's
// "algo" selects the primitive. Fills pub_hex with the embedded key on
// success.
typedef enum { RSIG_NONE = 0, RSIG_OK = 1, RSIG_BAD = 2, RSIG_MALFORMED = 3 } receipt_sig_state;
receipt_sig_state receipt_signature_check(const char *rec, size_t n, char pub_hex[SIGN_PUBHEX_CAP]);
// Generic signed records (R14.6): sign any JSON object file in place with
// the transcript's chain and signature objects (prev_path links the chain,
// NULL starts one); check prints OK/UNSIGNED/BAD and returns 0/1/2.
bool record_sign(const char *path, const char *sign_key_path, const char *prev_path);
int  record_check(const char *path, const char *trust_hex);
// The same verdict without printing (lineage walks many records): 0 signed
// and verifying (by trust_hex when given), 1 unsigned, 2 bad, malformed,
// untrusted, trailing bytes, or unreadable. pub_out gets the signer's key.
int  record_signature_state(const char *path, const char *trust_hex,
                            char pub_out[SIGN_PUBHEX_CAP]);
bool record_chain_hash(const char *path, char hex[65]);
// The provenance record a rewrite, merge, training or context-surgery step
// wrote beside ARTIFACT (<artifact>.quant/.merge/.train/.context.json),
// newest by mtime; false when it has none (R17.1 lineage).
bool record_sidecar(const char *artifact, char *out, size_t cap);

// Writes the transcript beside the run. Returns false (with the reason on
// stderr) on any failure; a partial transcript is never left installed.
bool transcript_write(const transcript_info *ti);

int envelope_report(const char *model_path, const char *runtime_version,
                    const char *backend, char *out, int cap);

// Load-time three-state ENFORCEMENT (slice 3). Resolves the state exactly as
// envelope_report does, then decides whether the load may proceed and what the
// caller should print. `forced` is the --force-uncertified flag; it only
// affects the OUTSIDE state.
//   OUTSIDE   + !forced -> returns FALSE (refuse the load); `msg` is the
//                          measured reason and how to override.
//   OUTSIDE   + forced  -> returns true;  `msg` is a loud override warning.
//   CERTIFIED / EXPERIMENTAL / INDETERMINATE -> returns true; `msg` is the
//                          informational banner (the same line envelope_report
//                          would produce).
//   UNCLASSIFIED (no manifest) -> returns true; `msg` is "" — a model outside
//                          the certification pipeline loads quietly, no banner.
// It is fail-open on doubt: an unreadable/unknown/foreign manifest is
// INDETERMINATE and never blocks a load — a wrong refusal is worse than none.
// Only a MATCHING outside-envelope verdict refuses. `*out_state`
// (may be NULL) receives the resolved envelope_state. `msg` is always
// NUL-terminated when cap > 0.
// The manifest's word for a state: "certified", "outside-envelope",
// "experimental", "indeterminate" (a sidecar that could not judge this run)
// or "unclassified" (no sidecar).
const char *envelope_state_word(int state);

bool envelope_gate(const char *model_path, const char *runtime_version,
                   const char *backend, bool forced,
                   char *msg, int cap, int *out_state);

#endif
