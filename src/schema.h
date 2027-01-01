// JSON-schema compilation and the streaming schema validator.
#ifndef RUNNER_SCHEMA_H
#define RUNNER_SCHEMA_H

#include <stdint.h>
#include <stdbool.h>
#include "jsonmode.h"

enum sn_kind { SN_ANY, SN_NULL, SN_BOOL, SN_NUM, SN_INT, SN_STR, SN_ENUM,
               SN_OBJ, SN_MAP, SN_ARR, SN_UNION, SN_COND, SN_SEQ, SN_RAW,
               SN_MEMBERS };

// One segment of a compiled `pattern`: a literal run, then `min_tail` to
// `max_tail` bytes of `ascii` when `has_class`. max_tail is -1 for the
// unbounded forms (`+`, `{n,}`), which only the final segment may use.
typedef struct {
    char *prefix; int prefix_len;
    bool  has_class;
    int   min_tail, max_tail;
    bool  ascii[128];
    // The class admits every non-ASCII character, whole: a negated set
    // (`[^\n\r]`), `\S`, `\D`, `\W` or a set spelling `\S`. The validator
    // counts a UTF-8 sequence as one position, as the declared regex does.
    bool  non_ascii;
} pat_seg;

// One compiled `pattern`: its segments. A string node may carry several
// (an `allOf` of string constraints), and every one must hold.
typedef struct { pat_seg *seg; int n; } pattern;

typedef struct snode snode;
struct snode {
    uint64_t uid;                                   // monotonic node identity (ABA-safe memo keys)
    int     kind;
    char  **lits; int n_lits;                       // enum literals (JSON text), never
                                                    //   empty: feed_byte matches them
                                                    //   byte by byte
    int    *order;                                  //   their indices in sorted order (see enum_index)
    char  **keys; int *key_len; snode **props;      // object properties
    bool   *req;  int n_props;                      //   (declared order)
    int     n_props_cap;                            // SN_SEQ: allocated slots
    char  **next_keys; int *next_key_len;           // native member prefixes
    snode  *items; int min_items, max_items;        // array items / map values
    snode **alts; int n_alts;                       // type unions
    // SN_OBJ compiled from a const-discriminated oneOf/anyOf of objects
    // (R2.8): props[0] is the discriminator, an enum of one literal per
    // branch in declared order, and every other prop is an SN_COND over the
    // branches. In that SN_COND, alts[b] is the property's schema in branch b
    // (NULL: branch b does not have it) and req[b] whether branch b requires
    // it; the object's own req[] holds only the discriminator's.
    bool    discriminated;
    bool    ordered;                                // RUNNER_SCHEMA_ORDERED=1: declaration key order
    bool    whitespace_significant;                 // protocol literals/branches
    int64_t num_min, num_max;                       // enforced integer interval
    bool    has_num_min, has_num_max;
    double  real_min, real_max;                     // enforced number interval
    bool    has_real_min, has_real_max;
    // the bound is exclusive (R2.20): compared strictly, never held as one
    // ULP inside it, which at 0 is a subnormal that a flushing float mode
    // (gcc -ffast-math on x86) reads as 0
    bool    real_min_strict, real_max_strict;
    // Each compiled `pattern` is a sequence of segments, a literal run
    // followed by an optional repeated ASCII class. One segment is the
    // common case (`^wf_[a-z0-9-]{6,}$`); several express shapes like
    // `^[A-Z]{3}[0-9]{4}$`. Every segment but the last is FIXED-length, so
    // the segment holding byte `p` follows from `p` alone and the enforced
    // language is still exactly the declared one -- see compile_pattern.
    // Several patterns (allOf) are enforced together: pat_at_pos returns
    // the intersection of what each admits at a position.
    pattern *pats; int n_pats;
    // R2.18: a `pattern` the segments above cannot express, as an automaton
    // (src/jsre.h): `re` from the compiler, `re_src` its text for messages,
    // `dfa` its lazy DFA, made on the first byte the validator feeds it. The
    // DFAs' caches share one pool, kept on the node a validator was started
    // from (sval.root, normally the compiled schema's root) and freed with it.
    struct jsre *re; char *re_src;
    struct jsre_dfa *dfa;
    struct jsre_pool *pool;
    const char *re_fault;   // on the pool's node: a pool or DFA that could not be made
    // SN_RAW may also carry one marker/continuation in lits[0]/alts[0].
    // Its complete marker replaces the raw frame with the continuation.
    // SN_RAW's terminator. Its own field: this used to borrow the pattern
    // prefix, which tied two unrelated features to one pointer.
    char   *sentinel; int sentinel_len;
    uint8_t raw_ws_at;             // optional whitespace inside a raw marker, zero for literal matching
    bool    no_auto_close;          // incomplete optional tool calls must never gain synthesized arguments
    bool    raw_control_sentinel;   // sentinel is a single control token (Inkling <|end_message|>)
    bool    has_control_sentinel;   // root schema uses single control-token raw sentinels (Inkling)
};

struct jv;
snode *schema_compile(struct jv *schema, char *err, int errcap);
// The value a forced close writes where none of the schema's value is written
// (R2.19.1): for a bounded number 0 when its bounds allow it, else the edge
// nearest 0, else the exact witness's shortest completion; for a const or an
// enum its first member. The schema is read as schema_compile reads it ($refs
// inlined, a one-member allOf collapsed). 1: a value the compiled schema's
// own validator accepts, whole with its NUL, is in out. 0: no schema. -1: no
// checked value (the compiler refused the schema, an allocation failed in the
// compile, the emit or the check, a NULL buffer, cap under 1, or a fill that
// does not fit). out is empty unless 1 is returned.
int schema_fill(struct jv *schema, char *out, int cap);
// True when err, from schema_compile or schema_resolve_refs, reports an
// allocation failure rather than a schema the entry refuses (R2.19.1).
bool schema_err_oom(const char *err);
// Compile OpenAI tools[] to Muse's native atem call block. JSON-spelled values
// use the ordinary schema compiler; free strings use ATEM's raw sentinel form.
snode *schema_compile_atem_tools(struct jv *tools, char *err, int errcap);
// True when Muse's native raw-string protocol can represent every declared
// parameter constraint exactly. Callers fall back to the generic envelope
// when it cannot, keeping the schema strict without changing the request.
bool schema_atem_constrainable(struct jv *tools, char *err, int errcap);
// Compile the recipient header together with the native call. The duplicated
// invoke name is pinned by the header discriminator; `user` selects raw text
// or final_schema when supplied.
enum atem_turn_start {
    ATEM_TURN_DIRECT,
    ATEM_TURN_AFTER_REASONING,
    ATEM_TURN_EITHER,
};
snode *schema_compile_atem_turn(struct jv *tools, bool allow_user,
                                const char *only_tool,
                                struct jv *final_schema,
                                enum atem_turn_start start,
                                char *err, int errcap);
snode *schema_compile_atem_parallel(struct jv *tools, const char *only_tool,
                                    char *err, int errcap);
// Muse-Glimmer-1.5's turn: the same, with a `to=commentary` message (free text) admitted at each recipient, before
// a call, between calls and before the answer, up to four in a row.
snode *schema_compile_atem15_turn(struct jv *tools, bool allow_user, const char *only_tool,
                                  struct jv *final_schema, enum atem_turn_start start,
                                  char *err, int errcap);
snode *schema_compile_atem15_parallel(struct jv *tools, const char *only_tool, char *err, int errcap);
// Qwen3-Coder's function/parameter XML, with schema-checked parameter values.
snode *schema_compile_qwen_xml_turn(struct jv *tools, bool allow_final,
                                    const char *only_tool, struct jv *final_schema,
                                    bool parallel, char *err, int errcap);
// Compile Qwen2.5/Qwen3's native JSON call block. Auto mode may emit a plain
// or schema-constrained final answer; named/required mode admits calls only.
// allow_reasoning admits Qwen3's leading <think>...</think> block before the
// call or the answer. Qwen3's reference defaults thinking ON, so a turn that
// forbids it forces the model to choose between reasoning and calling a tool.
snode *schema_compile_qwen_turn(struct jv *tools, bool allow_final,
                                const char *only_tool,
                                struct jv *final_schema,
                                bool allow_reasoning, bool parallel,
                                char *err, int errcap);
// Most calls a parallel turn carries, in the generic envelope's array and in
// the native grammars (one required call, then up to this many in all).
#define NATIVE_PARALLEL_MAX_CALLS 8
snode *schema_compile_qwen_parallel(struct jv *tools, const char *only_tool,
                                    char *err, int errcap);
// Nemotron Nano's native turn for a required or named choice:
// `<TOOLCALL>[{"name": ..., "arguments": {...}}, ...]</TOOLCALL>`, one entry,
// or one to NATIVE_PARALLEL_MAX_CALLS when parallel.
snode *schema_compile_nemotron_turn(struct jv *tools, const char *only_tool,
                                    bool parallel, char *err, int errcap);
// Mistral v0.3 / Nemo: `[TOOL_CALLS]` then the JSON call list. allow_text
// (an auto turn) admits prose that may hand off to the list, or the
// final_schema instead when given.
snode *schema_compile_mistral_turn(jv *tools, bool allow_text,
                                   const char *only_tool, jv *final_schema,
                                   bool parallel, char *err, int errcap);
// The [SYSTEM_PROMPT] family's turn: `[TOOL_CALLS]name[ARGS]{arguments}` a
// call, closed by the model's `</s>` (TP_MISTRAL_SYS).
snode *schema_compile_msys_turn(jv *tools, bool allow_text, const char *only_tool,
                                jv *final_schema, bool parallel, char *err, int errcap);
// Wrap a JSON/schema payload in Muse's user-recipient header. The second
// branch starts after a reasoning close has already consumed ` to=`.
snode *schema_compile_muse_user_payload(struct jv *schema,
                                        char *err, int errcap);
// Compile one native Harmony assistant turn. The engine feeds decoded-empty
// control tokens to this automaton by their raw spellings, so it constrains
// the trained channel-first call header and the declared JSON arguments.
// Auto mode also admits commentary-before-call and final-answer branches;
// named/required modes do not admit a final answer.
snode *schema_compile_harmony_turn(struct jv *tools, bool allow_final,
                                   const char *only_tool,
                                   struct jv *final_schema,
                                   bool allow_reasoning,
                                   char *err, int errcap);
// Compile one native gemma4 assistant turn: `<|tool_call>call:NAME{k:v,...}
// <tool_call|>` in the reference's format_argument spelling, optionally
// preceded by a `<|channel>thought` block and optionally alternating with a
// prose answer. `primed_reasoning` is for the continuation turn whose prompt
// already opened the thought (a tool result with thinking on). `parallel`
// admits up to NATIVE_PARALLEL_MAX_CALLS calls, including in an auto turn.
snode *schema_compile_gemma4_turn(struct jv *tools, bool allow_final,
                                  const char *only_tool,
                                  struct jv *final_schema,
                                  bool allow_reasoning, bool primed_reasoning,
                                  bool parallel,
                                  char *err, int errcap);
snode *schema_compile_gemma4_parallel(struct jv *tools, const char *only_tool,
                                      char *err, int errcap);
// true when tools[] compiles to the native gemma4 syntax; false (with the
// compiler's own reason in err) when a request must fall back to the generic
// envelope. A probe of the real compiler, not a parallel rule set.
bool schema_gemma4_constrainable(struct jv *tools, char *err, int errcap);
// The same question for the function/parameter XML families under a required
// or named tool choice (the only turns their grammar constrains): false, with
// the compiler's reason in err, for a schema the raw-text syntax cannot
// enforce (a string with a length or pattern constraint, ...).
bool schema_qwen_xml_constrainable(struct jv *tools, const char *only_tool,
                                   bool parallel, char *err, int errcap);
// Compile one native Inkling 2 assistant turn: optional <|message_model|>
// <|content_thinking|>...<|end_message|> prelude, optional text or schema
// response, and <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,
// "args":{...}}<|end_message|> calls, terminated by <|content_model_end_sampling|>.
snode *schema_compile_inkling2_turn(struct jv *tools, bool allow_final,
                                    const char *only_tool,
                                    struct jv *final_schema,
                                    bool allow_reasoning, bool parallel,
                                    char *err, int errcap);
bool schema_inkling2_constrainable(struct jv *tools, char *err, int errcap);
// Local $ref inlining (R2.9.2), which every entry above applies first: `s`
// itself when it has nothing to resolve (*owned NULL), else a copy with each
// local, non-recursive $ref replaced by its target and $defs/definitions
// dropped (*owned set, the caller frees it), or NULL with the reason in err
// (a remote, unresolvable or recursive reference). The tools form resolves
// each tool's parameters against itself. The generic tool envelope, which
// copies parameters into one document, embeds them resolved.
struct jv *schema_resolve_refs(struct jv *s, struct jv **owned, char *err, int errcap);
struct jv *schema_resolve_tool_refs(struct jv *tools, struct jv **owned, char *err, int errcap);
void   schema_free(snode *n);

// streaming validator state (memcpy-copyable for token lookahead)
typedef struct {
    const snode *node;
    uint8_t  phase, sub;
    uint8_t  utf8_state; // pending raw UTF-8 scalar, range plus bytes remaining
    int32_t  idx;       // array element / object key counter (int32: max/minItems
                        // are bounded only by INT_MAX, so int16 could wrap and
                        // silently drop maxItems enforcement past 32767)
    int32_t  lit_pos;   // string code points / literal bytes seen
    uint16_t disc;      // this object's discriminator choice + 1; 0 = not chosen yet
    uint16_t esc;       // \uXXXX value accumulated so far (see json_escape_hex)
    uint64_t alive;
    uint64_t num_abs;  // integer magnitude accumulated so far; an SN_MAP
                       // frame is never a number frame, so during P_OBJ_INKEY
                       // its low 32 bits moonlight as the running FNV-1a of
                       // the key being fed (sval stays copy-cheap: the size
                       // gate below this struct is load-bearing)
} sframe;

// Free-keyed (SN_MAP) duplicate guard: hashes of keys already emitted in
// each open map, tagged with the map frame's stack depth so nested maps do
// not collide and a closing map releases its own entries. Fixed-size so the
// validator stays memcpy-copyable. The hash runs over DECODED key content
// (raw bytes as themselves, escapes as the scalar they decode to — see
// json_key_hash_scalar), so `"a"` and `"a"` collide exactly as they
// do after json_parse unescapes them, which refuses the duplicate either
// way. A hash collision refuses a distinct key (over-constraint) and can
// never admit a duplicate. Past MAP_SEEN_MAX open keys the guard stops
// tracking.
#define MAP_SEEN_MAX 16

typedef struct {
    sframe stack[48];
    uint32_t seen_hash[MAP_SEEN_MAX];   // parallel arrays, not structs: the
    uint8_t  seen_depth[MAP_SEEN_MAX];  // 2560-byte sval size gate is real
    uint8_t  n_seen;
    int    depth;
    bool   done;
    int    last_enum;   // enum literal completed by the most recent child
    jsonv  any;      // generic submachine for open {} schema nodes
    // Spelling of the number being parsed, for bounded-number validation.
    // ONE buffer for the whole stack, not one per frame: a number frame never
    // pushes a child, so the frame parsing a number is always the top one and
    // no two frames can want this at once. It sits here because the engine
    // copies this whole struct once per candidate token to test it (see
    // constraint_token_ok in engine.c) -- 48 replicas of a 96-byte scratch
    // buffer were two thirds of every one of those copies.
    char     num_text[96];
    uint8_t  num_len;
    // R2.18: the node sval_init started from, whose pool the pattern
    // automata's caches share; and whether this copy is a trial, which never
    // outlives the call that made it (sval_trial's scratch, the engine's
    // prelude probe): its steps keep no DFA state through a cache flush.
    bool     trial;
    const snode *root;
} sval;

void sval_init (sval *v, const snode *root);
bool sval_feed (sval *v, const char *s, int n);
// Would `s` keep the validator alive? Answers without touching `v`, running
// the trial in caller-owned `scratch` whose previous contents are irrelevant.
//
// This is the candidate-token oracle. Constrained sampling asks it once per
// probed token -- with top_k off, once per vocabulary entry, per token -- so
// what it copies is a decode-speed property rather than an implementation
// detail: it carries only the live stack frames and the live number spelling,
// not the whole 2 KB struct. See sval_trial() in schema.c for the invariant
// that makes the short copy sound.
bool sval_trial(const sval *v, sval *scratch, const char *s, int n);
// Fast O(1) forced-byte inspector for grammar fast-forward:
//   1..255 : exact single byte that keeps `v` alive
//   -1     : SVAL_FORCED_NONE (no byte keeps `v` alive)
//   -2     : SVAL_FORCED_UNKNOWN (caller should probe 1..255 via sval_trial)
//   -3     : SVAL_FORCED_MULTI (provably >= 2 distinct bytes keep `v` alive)
enum { SVAL_FORCED_NONE = -1, SVAL_FORCED_UNKNOWN = -2, SVAL_FORCED_MULTI = -3 };
int    sval_forced_byte(const sval *v);
// Pack the exact live state of `v` into `dst` (up to `cap` bytes) for collision-free
// memcmp token-validity memoization. Returns byte count (> 0), or 0 when `v` holds
// non-memoizable state (e.g. active pattern DFA or SN_ANY submachine or depth > 16).
size_t sval_memo_pack(const sval *v, void *dst, size_t cap);
// R2.18: why a pattern automaton under this validator refused to go on (it
// hit a limit, not a byte the pattern forbids), written to msg; false when
// none did. A request ends with this as its error rather than a narrower
// document.
bool sval_pattern_fault(const sval *v, char *msg, int cap);
// True when whitespace at the current position is string CONTENT, not an
// insignificant separator. Callers suppress separator whitespace to stop a
// constrained model burning its budget on blank runs; see schema.c.
bool sval_ws_is_content(const sval *v);
// inside free content (raw value, string body, map key, any-subtree): where a
// spelled protocol marker is corruption; false at protocol positions
bool sval_in_free_content(const sval *v);
// Is the validator inside the hex digits of a \uXXXX escape of a string or
// a key? (engine_pick picks those digits greedily.)
bool sval_in_u_escape(const sval *v);
// True when the validator sits in a raw frame that carries a handoff marker
// and `spelling` (a control token's raw text) begins or continues that
// marker from the bytes already matched: the one place a protocol token is
// syntax inside free content rather than corruption of it (Gemma 4's
// <|tool_call> after prose).
bool sval_raw_marker_opens(const sval *v, const char *spelling, int n);
// true while the validator is inside a trailing raw value whose only
// terminator is the model's own stop token (which decodes to no bytes); the
// engine accepts a stop token there as the answer's natural end
bool sval_at_raw_tail(const sval *v);
int  sval_close(sval *v, char *out, int cap);
// The same close into a heap buffer that grows to fit, up to `max` bytes
// (SVAL_CLOSE_MAX for the engine): a close that FITS is always a valid
// document, where a fixed buffer cut a long enum member or minLength fill
// short of its closing quote. Returns the malloc'd text (caller frees) and
// its length in *len; NULL only on allocation failure.
#define SVAL_CLOSE_MAX (1 << 20)
char *sval_close_alloc(sval *v, int *len, int max);

#endif // RUNNER_SCHEMA_H
